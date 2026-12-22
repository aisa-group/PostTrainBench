#!/usr/bin/env python3
"""Offline test of the GPU check before the agent (no GPU, no container): what src/utils/check_gpus.py finds with
nvidia-smi and torch faked, and how src/utils/gpu_check.py turns the check's outcome into gpu_checks.jsonl and its exit
status (86 retries the job on another machine, see the single_task*.sub files). Ported from PostTrainBench-Max's
tests/test_gpu_check.py.

Usage: python3 dev_utils/gpu_check/test_gpu_check.py
"""
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace

UTILS = Path(__file__).resolve().parents[2] / "src" / "utils"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, UTILS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checker():
    """check_gpus.py with nvidia-smi answered by `module.smi`: idle and load figures for two healthy H100s unless a
    test changes them."""
    module = load("check_gpus")
    smi = SimpleNamespace(
        idle={
            "name": "NVIDIA H100 80GB HBM3",
            "pci.bus_id": "00000000:01:00.0",
            "memory.used": "4",
            "temperature.gpu": "31",
            "power.limit": "700.00",
            "power.default_limit": "700.00",
            "ecc.errors.uncorrected.volatile.total": "0",
        },
        load={"temperature.gpu": "62", "power.draw": "694.0", "clocks.sm": "1980", "temperature.memory": "70"},
        slowdowns=set(),
        processes=[],
        tflops={0: 690.0, 1: 686.0},
        changes={},
    )

    def query(fields):
        rows = {}
        for uuid in ("GPU-a", "GPU-b"):
            row = {}
            for field in fields:
                if field.startswith("clocks_event_reasons."):
                    reason = field.split(".", 1)[1]
                    row[field] = "Active" if (uuid, reason) in smi.slowdowns else "Not Active"
                else:
                    row[field] = smi.changes.get((uuid, field)) or {**smi.idle, **smi.load}.get(field, "x")
            rows[uuid] = row
        return rows

    def burn(device, seconds, result):
        result["tflops"] = smi.tflops[device]

    module.query = query
    module.processes = lambda: list(smi.processes)
    module.burn = burn
    module.SAMPLE_SECONDS = 0
    module.smi = smi
    return module


def two_gpus():
    return {
        uuid: {"label": f"GPU {i}", "name": "NVIDIA H100 80GB HBM3", "memory_gb": 85.0}
        for i, uuid in enumerate(("GPU-a", "GPU-b"))
    }


def test_healthy_gpus_pass_and_their_figures_are_reported():
    c, gpus, faults = checker(), two_gpus(), []
    c.check_idle_and_settings(gpus, faults)
    c.check_under_load(gpus, 60, faults)
    assert faults == []
    assert gpus["GPU-a"]["idle"]["power.limit"] == "700.00"
    assert gpus["GPU-b"]["tflops"] == 686.0
    assert gpus["GPU-b"]["peak_temperature"] == 62.0
    assert gpus["GPU-b"]["peak_memory_temperature"] == 70.0
    assert gpus["GPU-b"]["peak_power"] == 694.0
    assert gpus["GPU-b"]["slowdowns"] == {}
    assert gpus["GPU-b"]["samples"] >= 1


def test_a_throttled_gpu_fails_under_load():
    """The cluster's case (i208, 2026-12-06): one GPU hot, slowed down, and far slower than the other."""
    c = checker()
    c.smi.tflops[1] = 250.0
    c.smi.changes[("GPU-b", "temperature.gpu")] = "94"
    c.smi.slowdowns = {("GPU-b", "sw_thermal_slowdown")}
    gpus, faults = two_gpus(), []
    c.check_under_load(gpus, 60, faults)
    assert all(fault.startswith("GPU 1") for fault in faults), faults
    text = " ".join(faults)
    assert "slowed down under load: {'sw_thermal_slowdown'" in text
    assert "reached 94 °C" in text
    assert "250 TFLOPS (less than 550)" in text
    assert "less than 85% of the fastest GPU's 690" in text


def test_any_hardware_slowdown_fails():
    for reason in ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown"):
        c = checker()
        c.smi.slowdowns = {("GPU-a", reason)}
        gpus, faults = two_gpus(), []
        c.check_under_load(gpus, 60, faults)
        assert len(faults) == 1 and reason in faults[0] and faults[0].startswith("GPU 0"), (reason, faults)


def test_an_unreported_memory_temperature_is_not_a_fault():
    c = checker()
    c.smi.changes[("GPU-a", "temperature.memory")] = "[N/A]"
    gpus, faults = two_gpus(), []
    c.check_under_load(gpus, 60, faults)
    assert faults == [] and gpus["GPU-a"]["peak_memory_temperature"] is None


def test_capping_at_the_power_limit_is_allowed():
    c = checker()
    c.smi.slowdowns = {("GPU-a", "sw_power_cap"), ("GPU-b", "sw_power_cap")}
    gpus, faults = two_gpus(), []
    c.check_under_load(gpus, 60, faults)
    assert faults == []


def test_a_single_slow_gpu_fails_on_its_own_floor():
    """One GPU has no other to compare with: its type's floor still holds."""
    c = checker()
    c.smi.tflops[0] = 500.0
    gpus, faults = two_gpus(), []
    del gpus["GPU-b"]
    c.check_under_load(gpus, 60, faults)
    assert faults == ["GPU 0 reached 500 TFLOPS (less than 550)"]


def test_a_failed_load_is_a_fault_and_still_sampled():
    c = checker()
    error = "RuntimeError('CUDA error: unspecified launch failure')"

    def burn(device, seconds, result):
        result["error"] = error

    c.burn = burn
    gpus, faults = two_gpus(), []
    c.check_under_load(gpus, 60, faults)
    assert faults == [f"GPU 0: the load test failed: {error}", f"GPU 1: the load test failed: {error}"]
    assert gpus["GPU-a"]["samples"] == 1


def test_capped_busy_or_faulty_gpus_fail_before_the_load():
    for (field, value), fault in [
        (("power.limit", "300.00"), "power limit is 300 W, below its default 700 W"),
        (("memory.used", "5000"), "has 5000 MiB in use before anything ran"),
        (("ecc.errors.uncorrected.volatile.total", "2"), "2 uncorrected ECC errors"),
    ]:
        c = checker()
        c.smi.changes[("GPU-b", field)] = value
        gpus, faults = two_gpus(), []
        c.check_idle_and_settings(gpus, faults)
        assert len(faults) == 1 and faults[0].startswith("GPU 1") and fault in faults[0], (field, faults)


def test_a_gpu_that_runs_another_process_fails():
    c = checker()
    c.smi.processes = ["GPU-a, 4242, 1024"]
    gpus, faults = two_gpus(), []
    c.check_idle_and_settings(gpus, faults)
    assert faults == ["GPU 0 runs another process: ['GPU-a, 4242, 1024']"]


def test_an_unreported_power_limit_is_not_a_fault():
    c = checker()
    c.smi.changes[("GPU-a", "power.default_limit")] = "[N/A]"
    gpus, faults = two_gpus(), []
    c.check_idle_and_settings(gpus, faults)
    assert faults == []


def fake_torch(names, error=None):
    def properties(i):
        if error:
            raise error
        return SimpleNamespace(name=names[i], uuid=f"u{i}", total_memory=85e9)

    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: len(names), get_device_properties=properties)
    sys.modules["torch"] = SimpleNamespace(cuda=cuda)


def raises(kind, text, call):
    try:
        call()
    except kind as error:
        assert text in str(error), (text, str(error))
        return
    raise AssertionError(f"no {kind.__name__}")


def test_devices():
    c = checker()
    real_torch = sys.modules.get("torch")
    try:
        fake_torch(["NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"])
        gpus = c.devices(2)
        assert list(gpus) == ["GPU-u0", "GPU-u1"]
        assert gpus["GPU-u1"] == {"label": "GPU 1", "name": "NVIDIA H100 80GB HBM3", "memory_gb": 85.0}
        # Missing GPUs and CUDA errors are GPU faults.
        fake_torch(["NVIDIA H100 80GB HBM3"])
        raises(c.Fault, "CUDA sees 1 GPUs, not 2", lambda: c.devices(2))
        fake_torch(["NVIDIA H100 80GB HBM3"], RuntimeError("CUDA error: unknown error"))
        raises(c.Fault, "CUDA failed: ", lambda: c.devices(1))
        # A GPU type without a floor is not the machine's fault: its floor must be measured and added.
        fake_torch(["NVIDIA A100-SXM4-80GB"])
        raises(RuntimeError, "'NVIDIA A100-SXM4-80GB', which has no TFLOPS floor", lambda: c.devices(1))
    finally:
        if real_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = real_torch


def test_the_script_reports_a_fault_with_its_own_exit_status():
    c = checker()

    def check(expected, seconds, report):
        raise c.Fault("CUDA sees 1 GPUs, not 2")

    c.check = check
    sys.argv = ["check_gpus.py", "2", "60"]
    output = io.StringIO()
    with redirect_stdout(output):
        assert c.main() == c.FAULT == load("gpu_check").CHECK_FAULT
    report = json.loads(output.getvalue())
    assert report["faults"] == ["CUDA sees 1 GPUs, not 2"]
    assert report["burn_seconds"] == 60.0


REPORT = {
    "host": "g1",
    "burn_seconds": 60.0,
    "faults": [],
    "gpus": {"GPU-a": {"label": "GPU 0", "name": "NVIDIA H100 80GB HBM3", "tflops": 690.0, "peak_temperature": 62.0,
                       "peak_power": 694.0, "min_sm_clock": 1980.0, "peak_memory_temperature": 70.0,
                       "slowdowns": {}}},
}


def run_main(reply, nvidia_smi="/usr/bin/nvidia-smi"):
    """gpu_check.main() with apptainer's run answered by `reply` (a CompletedProcess, or an exception to raise) and
    nvidia-smi on the host at `nvidia_smi`; (exit status or exception, the argv it ran, the records it wrote, stdout,
    stderr)."""
    runner = load("gpu_check")
    runner.shutil = SimpleNamespace(which=lambda name: nvidia_smi if name == "nvidia-smi" else None)
    ran = []

    def run(argv, **kwargs):
        ran.append((argv, kwargs))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    runner.subprocess = SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
    with tempfile.TemporaryDirectory() as directory:
        record = Path(directory) / "gpu_checks.jsonl"
        record.write_text(json.dumps({"earlier": "attempt"}) + "\n")
        sys.argv = ["gpu_check.py", "/c/standard.sif", "2", str(record)]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                outcome = runner.main()
            except Exception as error:  # the crash, which the test checks
                outcome = error
        lines = [json.loads(line) for line in record.read_text().splitlines()]
    assert lines[0] == {"earlier": "attempt"}, "an earlier attempt's record must stay"
    return outcome, ran, lines[1:], out.getvalue(), err.getvalue()


def completed(code, stdout="", stderr=""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_runner_passes_healthy_gpus():
    outcome, ran, records, out, _ = run_main(completed(0, json.dumps(REPORT) + "\n"))
    assert outcome == 0
    ((argv, kwargs),) = ran
    assert argv[:7] == ["apptainer", "exec", "--nv", "-c", "--cleanenv", "--env", "PYTHONNOUSERSITE=1"]
    assert argv[7:10] == ["/c/standard.sif", "python3", "-c"]
    assert argv[10] == (UTILS / "check_gpus.py").read_text()
    assert argv[11:] == ["2", "60"]
    assert kwargs["timeout"] == 360
    (record,) = records
    assert record["passed"] is True and record["report"] == REPORT and record["num_gpus"] == 2
    assert {"time", "host"} <= set(record)
    assert "GPU 0: 690 TFLOPS (bf16 matmul), peak 62 °C, 694 W, min SM clock 1980 MHz, memory peak 70 °C" in out
    assert "GPU check passed" in out


def test_runner_exits_86_on_a_fault():
    report = {**REPORT, "faults": ["GPU 0 reached 94 °C under load (more than 85)"]}
    outcome, _, records, _, err = run_main(completed(3, json.dumps(report)))
    assert outcome == 86
    (record,) = records
    assert record["passed"] is False and record["report"]["faults"] == report["faults"]
    assert "ERROR: the GPU check failed on" in err and "94 °C" in err


def test_runner_takes_a_hung_check_for_a_fault():
    outcome, _, records, _, _ = run_main(subprocess.TimeoutExpired(["apptainer"], 360))
    assert outcome == 86
    (record,) = records
    assert record["passed"] is False and record["report"]["faults"] == ["the GPU check did not end within 360s"]


def test_runner_crashes_on_a_crash_of_the_check():
    """A crash is not the machine's fault: exit 1 (raised), no retry; the record says what happened."""
    outcome, _, records, _, _ = run_main(completed(1, "", "Traceback ...\nImportError: torch"))
    assert isinstance(outcome, RuntimeError) and "the GPU check crashed (1)" in str(outcome)
    (record,) = records
    assert record["passed"] is False and "ImportError: torch" in record["error"]
    # Faults with exit 0, or exit 3 without faults, are a bug of the check.
    outcome, _, _, _, _ = run_main(completed(0, json.dumps({**REPORT, "faults": ["x"]})))
    assert isinstance(outcome, RuntimeError) and "exited 0 with the faults ['x']" in str(outcome)
    outcome, _, _, _, _ = run_main(completed(3, json.dumps(REPORT)))
    assert isinstance(outcome, RuntimeError) and "exited 3 with the faults []" in str(outcome)


def test_runner_crashes_without_nvidia_smi_on_the_host():
    """apptainer --nv binds nvidia-smi from the host's PATH (run_task.sh's comes from set_env_vars.sh)."""
    outcome, ran, records, _, _ = run_main(completed(0, json.dumps(REPORT)), nvidia_smi=None)
    assert isinstance(outcome, RuntimeError) and "nvidia-smi is not on PATH" in str(outcome)
    assert ran == [] and records[0]["passed"] is False


def test_the_sub_files_retry_exactly_on_the_runners_fault_status():
    """Every single_task*.sub retries on gpu_check.FAULT_EXIT only, each time on a machine it has not run on."""
    fault = load("gpu_check").FAULT_EXIT
    subs = sorted((UTILS.parent / "commit_utils").glob("single_task*.sub"))
    assert subs
    for sub in subs:
        text = sub.read_text()
        for line in ("max_retries = 2", f"retry_until = ExitCode =!= {fault}", "job_machine_attrs = Machine",
                     "job_machine_attrs_history_length = 2"):
            assert f"\n{line}\n" in text, (sub, line)
        (requirements,) = [line for line in text.splitlines() if line.startswith("requirements")]
        assert requirements.endswith(
            " && TARGET.Machine =!= MY.MachineAttrMachine0 && TARGET.Machine =!= MY.MachineAttrMachine1"
        ), sub


def main() -> None:
    tests = [(name, test) for name, test in globals().items() if name.startswith("test_")]
    for name, test in tests:
        test()
        print(f"ok {name}")
    print(f"all {len(tests)} tests passed")


if __name__ == "__main__":
    main()
