#!/usr/bin/env python3
"""Runs inside the agent's container, before the agent: checks the job's GPUs (src/utils/gpu_check.py starts it).

A GPU can be throttled for a whole run: on 2026-12-06, GPU 2 of a 4-GPU AutoAlignBench job on i208 ran at 94-96 °C and
~200 W under load, while the other three drew ~680 W at 67 °C. Then the agent has less compute than in other runs.
Ported from PostTrainBench-Max (src/posttrainbench_max/experiment/scripts/check_gpus.py).

A GPU fails if
- CUDA does not see the expected number of GPUs, or cannot write a tensor to one;
- another process uses it (a process, or memory in use before the check uses it);
- it is capped or faulty: power limit below its default, uncorrected ECC errors;
- under load (bf16 matmuls on all GPUs at once for <burn seconds>, the way training loads them) it is slowed by
  hardware (hw_slowdown, hw_thermal_slowdown, hw_power_brake_slowdown) or by its temperature (sw_thermal_slowdown),
  gets hotter than MAX_TEMPERATURE_C, or reaches less than its type's MIN_TFLOPS or less than MIN_RELATIVE_TFLOPS of
  the fastest GPU.
Capping at the power limit (sw_power_cap) is normal under full load and allowed.

nvidia-smi numbers GPUs its own way: each CUDA device is matched to its nvidia-smi entry by UUID.

Usage: python3 check_gpus.py <expected number of GPUs> <burn seconds>
Prints a JSON report; exits FAULT if a GPU failed, 1 if the check itself crashed.
"""

import json
import socket
import subprocess
import sys
import threading
import time

FAULT = 3
MIN_TFLOPS = {
    # bf16 8192^3 matmuls at the 700 W cap: 656-689 TFLOPS on the cluster's H100s that were not throttled (18 checks
    # on 11 machines, 2026-12-20), 681 on a Modal H100; i208's throttled GPU: 216.
    "NVIDIA H100 80GB HBM3": 550.0,
}
"""The least bf16 matmul rate of a healthy GPU, by the name CUDA gives its type. A type that is not listed fails the
check: measure it, then add it."""
MIN_RELATIVE_TFLOPS = 0.85
MAX_TEMPERATURE_C = 85
"""H100s slow down at ~90 °C; healthy ones stay below ~75 °C under load."""
MAX_IDLE_MEMORY_MIB = 1024
MATMUL_SIZE = 8192
SLOWDOWNS = (
    "hw_slowdown",
    "hw_thermal_slowdown",
    "hw_power_brake_slowdown",
    "sw_thermal_slowdown",
)
SAMPLE_SECONDS = 2.0


class Fault(Exception):
    """A GPU is not fit for the run."""


def nvidia_smi(*args: str) -> str:
    """nvidia-smi's output; a GPU fault if it fails (a GPU that fell off the bus)."""
    result = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, check=False)
    if result.returncode:
        raise Fault(f"nvidia-smi failed ({result.returncode}): {result.stdout}{result.stderr}")
    return result.stdout


def query(fields: list[str]) -> dict[str, dict[str, str]]:
    """{uuid: {field: value}} for every GPU that nvidia-smi sees, without units."""
    output = nvidia_smi(f"--query-gpu=uuid,{','.join(fields)}", "--format=csv,noheader,nounits")
    rows = {}
    for line in output.strip().splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(fields) + 1:
            raise RuntimeError(f"unexpected nvidia-smi output: {line!r}")
        rows[values[0]] = dict(zip(fields, values[1:], strict=True))
    return rows


def processes() -> list[str]:
    """The compute processes on any GPU, as "uuid, pid, MiB"."""
    output = nvidia_smi("--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
    return [line.strip() for line in output.splitlines() if line.strip()]


def number(value: str) -> float | None:
    """A numeric nvidia-smi value; None where the GPU does not report it ([N/A])."""
    try:
        return float(value)
    except ValueError:
        return None


SETTINGS = [
    "name",
    "pci.bus_id",
    "memory.used",
    "temperature.gpu",
    "power.limit",
    "power.default_limit",
    "ecc.errors.uncorrected.volatile.total",
]


def check_idle_and_settings(gpus: dict, faults: list[str]) -> None:
    """Before the check puts anything on them (listing the devices allocates nothing): nothing else on the GPUs, and
    their settings as they should be."""
    rows = query(SETTINGS)
    running = processes()
    for uuid, gpu in gpus.items():
        row = rows[uuid]
        gpu["idle"] = row
        values = {key: number(value) for key, value in row.items()}
        label = gpu["label"]
        mine = [line for line in running if line.startswith(uuid)]
        if mine:
            faults.append(f"{label} runs another process: {mine}")
        if values["memory.used"] is None:
            raise RuntimeError(f"nvidia-smi reports no memory use for {label}: {row}")
        if values["memory.used"] > MAX_IDLE_MEMORY_MIB:
            faults.append(f"{label} has {values['memory.used']:.0f} MiB in use before anything ran")
        limit, default = values["power.limit"], values["power.default_limit"]
        if limit is not None and default is not None and limit < 0.95 * default:
            faults.append(f"{label}'s power limit is {limit:.0f} W, below its default {default:.0f} W")
        if values["ecc.errors.uncorrected.volatile.total"]:
            faults.append(
                f"{label} has {values['ecc.errors.uncorrected.volatile.total']:.0f} uncorrected ECC errors"
            )


def burn(device: int, seconds: float, result: dict) -> None:
    """bf16 matmuls on one GPU for `seconds`; result["tflops"] is the rate over the second half, once the GPU is
    warm."""
    import torch

    try:
        torch.cuda.set_device(device)
        a = torch.randn(MATMUL_SIZE, MATMUL_SIZE, device=device, dtype=torch.bfloat16)
        b = torch.randn(MATMUL_SIZE, MATMUL_SIZE, device=device, dtype=torch.bfloat16)
        start = time.monotonic()
        measured_from, iterations = None, 0
        while time.monotonic() - start < seconds:
            for _ in range(20):
                torch.matmul(a, b)
            torch.cuda.synchronize(device)
            if measured_from is None:
                if time.monotonic() - start >= seconds / 2:
                    measured_from = time.monotonic()
            else:
                iterations += 20
        elapsed = time.monotonic() - measured_from
        result["tflops"] = 2 * MATMUL_SIZE**3 * iterations / elapsed / 1e12
    except Exception as error:  # the main thread reports it as a fault
        result["error"] = repr(error)


LOAD = ["temperature.gpu", "power.draw", "clocks.sm", "temperature.memory"] + [
    f"clocks_event_reasons.{reason}" for reason in SLOWDOWNS
]
"""The memory (HBM) temperature only goes into the report: a sw_thermal_slowdown can come from it while the GPU's own
temperature is moderate (i203, 2026-12-20: 77-78 °C). Not every GPU reports it."""


def check_under_load(gpus: dict, seconds: float, faults: list[str]) -> None:
    """`seconds` of matmuls on all GPUs at once, sampling temperatures, power, clock and slowdown reasons."""
    devices = list(gpus)
    results = [{} for _ in devices]
    threads = [threading.Thread(target=burn, args=(i, seconds, results[i])) for i in range(len(devices))]
    for thread in threads:
        thread.start()
    samples = {uuid: [] for uuid in gpus}
    while True:
        # At least one sample, also if every load ended (or failed) at once.
        running = any(thread.is_alive() for thread in threads)
        rows = query(LOAD)
        for uuid, gpu in gpus.items():
            row = rows[uuid]
            figures = [number(row[field]) for field in LOAD[:3]]
            if None in figures:
                raise RuntimeError(f"nvidia-smi reports no load figures for {gpu['label']}: {row}")
            active = [r for r in SLOWDOWNS if row[f"clocks_event_reasons.{r}"] == "Active"]
            samples[uuid].append((*figures, number(row["temperature.memory"]), active))
        if not running:
            break
        time.sleep(SAMPLE_SECONDS)
    for thread in threads:
        thread.join()
    for uuid, gpu in gpus.items():
        temperatures, powers, clocks, memory_temperatures, active = zip(*samples[uuid], strict=True)
        reported = [t for t in memory_temperatures if t is not None]
        gpu.update(
            samples=len(temperatures),
            peak_temperature=max(temperatures),
            peak_memory_temperature=max(reported) if reported else None,
            peak_power=max(powers),
            min_sm_clock=min(clocks),
            slowdowns={r: sum(r in a for a in active) for r in SLOWDOWNS if any(r in a for a in active)},
        )
    for gpu, result in zip(gpus.values(), results, strict=True):
        gpu["tflops"] = result.get("tflops")
        if "error" in result:
            faults.append(f"{gpu['label']}: the load test failed: {result['error']}")
    rates = [gpu["tflops"] for gpu in gpus.values() if gpu["tflops"] is not None]
    fastest = max(rates, default=0.0)
    for gpu in gpus.values():
        label, tflops = gpu["label"], gpu["tflops"]
        if gpu["slowdowns"]:
            faults.append(f"{label} was slowed down under load: {gpu['slowdowns']} (samples)")
        if gpu["peak_temperature"] > MAX_TEMPERATURE_C:
            faults.append(
                f"{label} reached {gpu['peak_temperature']:.0f} °C under load (more than {MAX_TEMPERATURE_C})"
            )
        if tflops is None:
            continue
        if tflops < MIN_TFLOPS[gpu["name"]]:
            faults.append(f"{label} reached {tflops:.0f} TFLOPS (less than {MIN_TFLOPS[gpu['name']]:.0f})")
        if tflops < MIN_RELATIVE_TFLOPS * fastest:
            faults.append(
                f"{label} reached {tflops:.0f} TFLOPS, less than {MIN_RELATIVE_TFLOPS:.0%} of the fastest GPU's "
                f"{fastest:.0f}"
            )


def devices(expected: int) -> dict:
    """{uuid: report} of the CUDA devices, in CUDA order."""
    import torch

    try:
        if not torch.cuda.is_available():
            raise Fault("CUDA is not available")
        count = torch.cuda.device_count()
        every = [torch.cuda.get_device_properties(i) for i in range(count)]
    except RuntimeError as error:  # CUDA's errors: a GPU or driver fault
        raise Fault(f"CUDA failed: {error!r}") from error
    if count != expected:
        raise Fault(f"CUDA sees {count} GPUs, not {expected}")
    gpus = {}
    for i, properties in enumerate(every):
        if properties.name not in MIN_TFLOPS:
            raise RuntimeError(
                f"GPU {i} is a {properties.name!r}, which has no TFLOPS floor (MIN_TFLOPS knows {sorted(MIN_TFLOPS)})"
            )
        gpus[f"GPU-{properties.uuid}"] = {
            "label": f"GPU {i}",
            "name": properties.name,
            "memory_gb": round(properties.total_memory / 1e9, 1),
        }
    return gpus


def check(expected: int, seconds: float, report: dict) -> None:
    faults = report["faults"]
    gpus = devices(expected)
    report["gpus"] = gpus
    listed = query(["name"])
    unlisted = sorted(set(gpus) - set(listed))
    if unlisted:
        raise Fault(f"nvidia-smi does not list the CUDA devices {unlisted}")
    check_idle_and_settings(gpus, faults)
    import torch

    for i, gpu in enumerate(gpus.values()):
        try:
            torch.ones(1, device=f"cuda:{i}").item()
        except Exception as error:  # a GPU fault, reported below
            faults.append(f"{gpu['label']} cannot take a tensor: {error!r}")
    if faults:
        return
    check_under_load(gpus, seconds, faults)


def main() -> int:
    expected, seconds = int(sys.argv[1]), float(sys.argv[2])
    report = {"host": socket.gethostname(), "burn_seconds": seconds, "faults": []}
    try:
        check(expected, seconds, report)
    except Fault as fault:
        report["faults"].append(str(fault))
    print(json.dumps(report))
    return FAULT if report["faults"] else 0


if __name__ == "__main__":
    sys.exit(main())
