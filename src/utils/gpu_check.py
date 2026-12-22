#!/usr/bin/env python3
"""Before anything else of a run (src/run_task.sh): are the job's GPUs healthy and running at full speed?

Runs src/utils/check_gpus.py in the agent's container with the job's GPUs (apptainer --nv, as the agent's sandbox): 60
seconds of bf16 matmuls on all GPUs at once; it fails a GPU that is slowed down by hardware or by its temperature, gets
hotter than 85 °C, is slow (TFLOPS), has a capped power limit, ECC errors, or another process on it (see there).
Appends the result to the run's gpu_checks.jsonl: time, machine, whether it passed, and the check's report (per GPU:
idle settings, TFLOPS, peak temperature and power, the samples with a slowdown) or what failed.

Exit status: 0 if the GPUs passed; FAULT_EXIT if a GPU failed or the check hung (a GPU that hangs CUDA hangs it); 1 if
the check crashed. run_task.sh then exits with the same status, and the single_task*.sub files run a job that exits
with FAULT_EXIT again on another machine (max_retries, retry_until, MachineAttrMachine*), at most twice. A new attempt
writes into the same result dir (the check runs before anything else is written there) and appends to the same
gpu_checks.jsonl.

Usage: python3 src/utils/gpu_check.py <container .sif> <number of GPUs> <gpu_checks.jsonl>
"""
import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

FAULT_EXIT = 86
"""run_task.sh's exit status for a GPU fault: the .sub files' retry_until retries the job on it, and only on it."""
CHECK_FAULT = 3
"""check_gpus.py's exit status when a GPU failed (1 is a crash of the check)."""
BURN_SECONDS = 60
"""How long the check loads the GPUs: long enough for a badly cooled GPU to heat up."""
CHECK_SECONDS = BURN_SECONDS + 300
"""Bound for the whole check: the container's and CUDA's start, the load, and nvidia-smi's calls."""


def run_check(container: str, num_gpus: int) -> dict:
    """check_gpus.py's report; its "faults" are empty if the GPUs passed."""
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError(f"nvidia-smi is not on PATH ({os.environ.get('PATH')}): apptainer --nv binds it into the "
                           "container from there")
    script = (Path(__file__).parent / "check_gpus.py").read_text()
    argv = [
        "apptainer", "exec", "--nv", "-c", "--cleanenv", "--env", "PYTHONNOUSERSITE=1", container,
        "python3", "-c", script, str(num_gpus), str(BURN_SECONDS),
    ]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=CHECK_SECONDS)
    except subprocess.TimeoutExpired:
        return {"faults": [f"the GPU check did not end within {CHECK_SECONDS}s"]}
    if result.returncode not in (0, CHECK_FAULT):
        raise RuntimeError(f"the GPU check crashed ({result.returncode}): {(result.stderr or result.stdout)[-3000:]}")
    report = json.loads(result.stdout)
    if (result.returncode == CHECK_FAULT) != bool(report["faults"]):
        raise RuntimeError(f"check_gpus.py exited {result.returncode} with the faults {report['faults']}")
    return report


def summary(report: dict) -> list[str]:
    """One line per GPU that got through the load."""
    lines = []
    for gpu in report.get("gpus", {}).values():
        if "tflops" not in gpu:
            continue
        tflops = "no" if gpu["tflops"] is None else f"{gpu['tflops']:.0f}"
        lines.append(
            f"  {gpu['label']}: {tflops} TFLOPS (bf16 matmul), peak {gpu['peak_temperature']:.0f} °C, "
            f"{gpu['peak_power']:.0f} W, min SM clock {gpu['min_sm_clock']:.0f} MHz"
            + ("" if gpu["peak_memory_temperature"] is None else f", memory peak {gpu['peak_memory_temperature']:.0f} °C")
            + (f", slowed down: {gpu['slowdowns']}" if gpu["slowdowns"] else "")
        )
    return lines


def main() -> int:
    container, num_gpus, record = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    host = socket.getfqdn()
    entry = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "host": host,
             "num_gpus": num_gpus}
    try:
        report = run_check(container, num_gpus)
    except Exception as error:
        with record.open("a") as output:
            output.write(json.dumps({**entry, "passed": False, "error": repr(error)}) + "\n")
        raise
    passed = not report["faults"]
    with record.open("a") as output:
        output.write(json.dumps({**entry, "passed": passed, "report": report}) + "\n")
    print(f"GPU check on {host} ({num_gpus} GPU(s), {BURN_SECONDS} s of load):")
    print("\n".join(summary(report)))
    if not passed:
        print(f"ERROR: the GPU check failed on {host}: {report['faults']}", file=sys.stderr)
        return FAULT_EXIT
    print("GPU check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
