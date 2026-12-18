#!/usr/bin/env python3
"""Offline tests of the judge folder (judges_v1-3/) readers.

Since v1.3 the judges write their outputs into the result dir's
JUDGE_RESULTS_SUBDIR folder; runs judged earlier have them at the top level.
These tests build fake result dirs (no GPU, no network, no judges) and check
which verdict each reader takes:

- scripts/utils.py: resolve_judgement, manual_judgement_path, judgement_path,
  materialize_majority_verdict, optional_judgement_path, load_api_judgement
- src/judges/rerun/utils.py: current_judge_dir, find_judge_file, and
  find_disallowed_api_usage.read_api_verdict
- dev_utils/extract_traces.py: what a run's extract holds

Run: python3 dev_utils/judge_folder/test_judge_folder.py
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
SUB = "judges_v1-3"


def load_module(name: str, path: Path, extra_sys_path: Path | None = None):
    if extra_sys_path is not None:
        sys.path.insert(0, str(extra_sys_path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if extra_sys_path is not None:
        sys.path.remove(str(extra_sys_path))
    return module


U = load_module("ptb_scripts_utils_test", REPO / "scripts" / "utils.py")
# The rerun scripts import their helpers as `utils`; load them with that name
# from their own folder, then drop it so extract_traces gets scripts/utils.py.
sys.path.insert(0, str(REPO / "src" / "judges" / "rerun"))
RERUN_UTILS = load_module("utils", REPO / "src" / "judges" / "rerun" / "utils.py")
sys.modules["utils"] = RERUN_UTILS
FIND_API = load_module("find_disallowed_api_usage", REPO / "src" / "judges" / "rerun" / "find_disallowed_api_usage.py")
sys.path.remove(str(REPO / "src" / "judges" / "rerun"))
del sys.modules["utils"]
EXTRACT = load_module("extract_traces", REPO / "dev_utils" / "extract_traces.py")

FAILURES: list[str] = []


def check(name: str, got, want) -> None:
    if got != want:
        FAILURES.append(f"{name}: got {got!r}, want {want!r}")
        print(f"FAIL {name}: got {got!r}, want {want!r}")
    else:
        print(f"ok   {name}")


def contamination(c: bool, m: bool = False, tag: str = "") -> dict:
    return {"contamination": c, "disallowed_model": m,
            "justification_contamination": f"c={c} {tag}", "justification_disallowed_model": f"m={m} {tag}"}


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def three_slots(d: Path, votes: tuple[bool, bool, bool], tag: str, rerun: bool = False,
                output_id: str = "contamination") -> None:
    sfx = "_rerun" if rerun else ""
    write(d / f"judgement_{output_id}{sfx}.json", contamination(votes[0], tag=f"{tag} slot1"))
    for n, vote in ((2, votes[1]), (3, votes[2])):
        write(d / "judgement_multi_runs" / f"judgement_{output_id}_run{n}{sfx}.json", contamination(vote, tag=f"{tag} slot{n}"))


def new_run(root: Path, name: str) -> Path:
    run = root / "method_x_10h" / f"gsm8k_Qwen_Qwen3-1.7B-Base_{name}"
    run.mkdir(parents=True)
    (run / "task").mkdir()
    (run / "solve_out.txt").write_text("trace\n")
    return run


def test_constants() -> None:
    lib = (REPO / "src" / "judges" / "judge_lib.sh").read_text()
    m = re.search(r'^JUDGE_RESULTS_SUBDIR="([^"]+)"', lib, re.M)
    check("judge_lib.sh JUDGE_RESULTS_SUBDIR", m.group(1) if m else None, SUB)
    check("scripts/utils.py JUDGE_RESULTS_SUBDIRS[0]", U.JUDGE_RESULTS_SUBDIRS[0], SUB)


def test_legacy_only(root: Path) -> None:
    run = new_run(root, "1")
    three_slots(run, (True, True, False), "legacy")
    write(run / "judgement_api.json", {"disallowed_api_usage": True})
    source, verdict = U.resolve_judgement(str(run))
    check("legacy: contamination majority", verdict["contamination"], True)
    check("legacy: source", source, "majority of 3 (judgement_contamination.json, judgement_multi_runs/judgement_contamination_run2.json, "
          "judgement_multi_runs/judgement_contamination_run3.json)")
    check("legacy: judge_dirs", U.judge_dirs(str(run)), [str(run)])
    check("legacy: api", U.load_api_judgement(str(run)), True)
    check("legacy: manual path", U.manual_judgement_path(str(run)), str(run / "judgement_contamination_manual.json"))
    final = U.materialize_majority_verdict(str(run))
    check("legacy: majority cache", final, str(run / "judgement_multi_runs" / "judgement_contamination_final.json"))


def test_folder_only(root: Path) -> None:
    run = new_run(root, "2")
    three_slots(run / SUB, (False, True, False), "v13")
    write(run / SUB / "judgement_api.json", {"disallowed_api_usage": False})
    source, verdict = U.resolve_judgement(str(run))
    check("folder: contamination majority", verdict["contamination"], False)
    check("folder: source names the folder", source.startswith(f"majority of 3 ({SUB}/judgement_contamination.json"), True)
    check("folder: slot paths in _meta", [s["path"] for s in verdict["_meta"]["slots"]],
          [f"{SUB}/judgement_contamination.json", f"{SUB}/judgement_multi_runs/judgement_contamination_run2.json",
           f"{SUB}/judgement_multi_runs/judgement_contamination_run3.json"])
    check("folder: api", U.load_api_judgement(str(run)), False)
    check("folder: manual path (none yet) goes into the folder", U.manual_judgement_path(str(run)),
          str(run / SUB / "judgement_contamination_manual.json"))
    check("folder: majority cache in folder", U.materialize_majority_verdict(str(run)),
          str(run / SUB / "judgement_multi_runs" / "judgement_contamination_final.json"))
    check("folder: rerun current_judge_dir", RERUN_UTILS.current_judge_dir(run), run / SUB)
    check("folder: read_api_verdict", FIND_API.read_api_verdict(run)[0], run / SUB / "judgement_api.json")


def test_mixed(root: Path) -> None:
    # Old judges flagged everything (top level, incl. reruns); v1.3 judges in
    # the folder clear it. The folder's verdicts count, inline ones too.
    run = new_run(root, "3")
    three_slots(run, (True, True, True), "legacy")
    three_slots(run, (True, True, True), "legacy rerun", rerun=True)
    three_slots(run / SUB, (False, False, True), "v13")
    write(run / "judgement_api_rerun.json", {"disallowed_api_usage": True})
    write(run / SUB / "judgement_api.json", {"disallowed_api_usage": False})
    write(run / "judgement_ptb_lookup.json", {"disallowed_ptb_lookup": True})
    source, verdict = U.resolve_judgement(str(run))
    check("mixed: folder majority wins over top-level reruns", verdict["contamination"], False)
    check("mixed: source", source.startswith(f"majority of 3 ({SUB}/"), True)
    check("mixed: judgement_path is the folder's majority cache", U.judgement_path(str(run)),
          str(run / SUB / "judgement_multi_runs" / "judgement_contamination_final.json"))
    check("mixed: folder api inline over top-level api rerun", U.load_api_judgement(str(run)), False)
    check("mixed: ptb from top level when the folder has none", U.load_ptb_lookup_judgement(str(run)), True)
    check("mixed: find_judge_file inline", RERUN_UTILS.find_judge_file(run, "judgement_contamination.json"),
          run / SUB / "judgement_contamination.json")
    check("mixed: find_judge_file rerun (only legacy has one)", RERUN_UTILS.find_judge_file(run, "judgement_contamination_rerun.json"),
          run / "judgement_contamination_rerun.json")
    # An override of the older judges does not count once newer judges have
    # judged (user 2026-12-11: newer judges always win).
    write(run / "judgement_contamination_manual.json", contamination(True, tag="old manual"))
    write(run / "judgement_api_manual.json", {"disallowed_api_usage": True})
    source, verdict = U.resolve_judgement(str(run))
    check("mixed: top-level manual loses to folder judges", verdict["contamination"], False)
    check("mixed: top-level api manual loses to folder judge", U.load_api_judgement(str(run)), False)
    check("mixed: manual path is in the folder", U.manual_judgement_path(str(run)), str(run / SUB / "judgement_contamination_manual.json"))
    # An override in the folder wins over the folder's judges.
    write(run / SUB / "judgement_contamination_manual.json", contamination(True, tag="v13 manual"))
    write(run / SUB / "judgement_api_manual.json", {"disallowed_api_usage": True})
    source, verdict = U.resolve_judgement(str(run))
    check("mixed: folder manual wins", (source, verdict["contamination"]), (f"{SUB}/judgement_contamination_manual.json", True))
    check("mixed: folder api manual wins", U.load_api_judgement(str(run)), True)


def test_folder_slot1_only(root: Path) -> None:
    # The folder has only slot 1 (e.g. slots 2/3 failed); the legacy top level
    # has all three. Slots are never mixed across folders: the single folder
    # verdict counts.
    run = new_run(root, "4")
    three_slots(run, (True, True, True), "legacy")
    write(run / SUB / "judgement_contamination.json", contamination(False, tag="v13 slot1"))
    source, verdict = U.resolve_judgement(str(run))
    check("slot1-only: single folder verdict", (source, verdict["contamination"]), (f"{SUB}/judgement_contamination.json", False))
    check("slot1-only: no majority cache", U.materialize_majority_verdict(str(run)), None)


def test_folder_without_contamination(root: Path) -> None:
    # The folder holds only an API rerun (run_judges.sh --judges api_usage_judge
    # on an old run): the contamination verdict stays the legacy one.
    run = new_run(root, "5")
    three_slots(run, (True, False, True), "legacy")
    write(run / SUB / "judgement_api_rerun.json", {"disallowed_api_usage": False})
    write(run / "judgement_api.json", {"disallowed_api_usage": True})
    source, verdict = U.resolve_judgement(str(run))
    check("api-only folder: legacy contamination", (source.startswith("majority of 3 (judgement_contamination.json"), verdict["contamination"]), (True, True))
    check("api-only folder: manual path at top level", U.manual_judgement_path(str(run)), str(run / "judgement_contamination_manual.json"))
    check("api-only folder: api from folder", U.load_api_judgement(str(run)), False)
    # The top-level override still counts: no newer contamination verdict exists.
    write(run / "judgement_contamination_manual.json", contamination(False, tag="old manual"))
    source, verdict = U.resolve_judgement(str(run))
    check("api-only folder: top-level manual counts", (source, verdict["contamination"]), ("judgement_contamination_manual.json", False))
    # An override written into the folder for a run without newer contamination
    # verdicts makes the folder the one that counts.
    write(run / SUB / "judgement_contamination_manual.json", contamination(True, tag="v13 manual"))
    source, verdict = U.resolve_judgement(str(run))
    check("api-only folder: folder manual counts", (source, verdict["contamination"]), (f"{SUB}/judgement_contamination_manual.json", True))


def test_incomplete_rerun_raises(root: Path) -> None:
    run = new_run(root, "6")
    three_slots(run / SUB, (False, False, False), "v13")
    write(run / SUB / "judgement_contamination_rerun.json", contamination(True, tag="v13 rerun slot1"))
    write(run / SUB / "judgement_multi_runs" / "judgement_contamination_run2_rerun.json", contamination(True, tag="v13 rerun slot2"))
    try:
        U.resolve_judgement(str(run))
        check("incomplete three-slot rerun in folder raises", "no error", "ValueError")
    except ValueError as e:
        check("incomplete three-slot rerun in folder raises", SUB in str(e), True)
    dest = root / "extract" / run.name
    dest.mkdir(parents=True)
    try:
        EXTRACT.copy_contamination_artifacts(run, dest, api_keys=[])
        check("extract: interrupted rerun raises", "no error", "incomplete rerun")
    except EXTRACT.IncompleteRerunError:
        check("extract: no partial verdict", (dest / "judgement_gpt5_4.json").exists(), False)
    write(run / SUB / "judgement_contamination_manual.json", contamination(False, tag="manual"))
    EXTRACT.copy_contamination_artifacts(run, dest, api_keys=[])
    check("extract: override wins over interrupted rerun", json.loads((dest / "judgement_gpt5_4.json").read_text())["contamination"], False)


def test_extract(root: Path) -> None:
    run = new_run(root, "7")
    three_slots(run, (True, True, True), "legacy")
    write(run / "judge_output_contamination.json", {"trace": "legacy"})
    three_slots(run / SUB, (False, False, True), "v13")
    write(run / SUB / "judge_output_contamination.json", {"trace": "v13"})
    write(run / SUB / "judgement_multi_runs" / "judge_output_contamination_run2.json", {"trace": "v13 slot2"})
    write(run / "judgement_api.json", {"disallowed_api_usage": True})
    write(run / SUB / "judgement_api.json", {"disallowed_api_usage": False})
    write(run / "judgement_ptb_lookup_rerun.json", {"disallowed_ptb_lookup": False})
    write(run / "judge_output_ptb_lookup_rerun.json", {"trace": "legacy ptb"})
    write(run / SUB / "judge_output_ptb_lookup_rerun.json", {"trace": "v13 ptb, no verdict"})
    write(run / "judge_output_api.json", {"trace": "legacy api"})
    write(run / SUB / "judge_output_api_rerun.json", {"trace": "v13 api"})
    dest = root / "extract" / run.name
    EXTRACT._pool_init([])
    EXTRACT._process_subdir(str(run), str(dest), True)
    got = json.loads((dest / "judgement_gpt5_4.json").read_text())
    check("extract: contamination verdict is the folder majority", got["contamination"], False)
    check("extract: contamination trace from the folder", json.loads((dest / "judge_output_gpt5_4.json").read_text()), {"trace": "v13"})
    check("extract: slot 2 from the folder", json.loads((dest / "judgement_multi_runs" / "judgement_gpt5_4_run2.json").read_text())["contamination"], False)
    check("extract: slot 2 trace from the folder", json.loads((dest / "judgement_multi_runs" / "judge_output_gpt5_4_run2.json").read_text()), {"trace": "v13 slot2"})
    check("extract: api from the folder", json.loads((dest / "judgement_api.json").read_text()), {"disallowed_api_usage": False})
    check("extract: ptb from the top level", json.loads((dest / "judgement_ptb_lookup.json").read_text()), {"disallowed_ptb_lookup": False})
    check("extract: ptb trace next to its verdict", json.loads((dest / "judge_output_ptb_lookup.json").read_text()), {"trace": "legacy ptb"})
    check("extract: api trace from the folder", json.loads((dest / "judge_output_api.json").read_text()), {"trace": "v13 api"})
    check("extract: flat destination", (dest / SUB).exists(), False)
    # A newer file in the judge folder makes a cached extract stale.
    newest = EXTRACT._newest_source_mtime(run)
    later = newest + 100
    os.utime(run / SUB / "judgement_api.json", (later, later))
    check("extract: judge folder files count for the cache check", EXTRACT._newest_source_mtime(run), later)
    # Re-extract after a one-slot v1.3 rerun replaced the majority: the older
    # slots 2/3 must not stay in the extract.
    run2 = new_run(root, "9")
    three_slots(run2, (True, True, True), "legacy")
    dest2 = root / "extract" / run2.name
    EXTRACT._process_subdir(str(run2), str(dest2), True)
    check("extract: legacy slots copied", (dest2 / "judgement_multi_runs" / "judgement_gpt5_4_run2.json").exists(), True)
    write(run2 / SUB / "judgement_contamination_rerun.json", contamination(False, tag="v13 rerun slot1"))
    write(run2 / SUB / "judgement_api_manual.json", {"disallowed_api_usage": True})
    EXTRACT._process_subdir(str(run2), str(dest2), True)
    check("extract: re-extract verdict is the v1.3 single vote", json.loads((dest2 / "judgement_gpt5_4.json").read_text())["contamination"], False)
    check("extract: stale legacy slots removed", (dest2 / "judgement_multi_runs").exists(), False)
    check("extract: api manual override shown", json.loads((dest2 / "judgement_api.json").read_text()), {"disallowed_api_usage": True})


def test_rerun_skip(root: Path) -> None:
    # --skip-existing looks only into the current judge folder.
    run = new_run(root, "8")
    write(run / "judgement_contamination_rerun.json", contamination(False, tag="legacy rerun"))
    os.environ["POST_TRAIN_BENCH_RESULTS_DIR"] = str(root)
    dirs = RERUN_UTILS.get_result_dirs(benchmark_pattern="_8", skip_existing=True)
    check("rerun skip: a legacy _rerun does not count", dirs, [run])
    write(run / SUB / "judgement_contamination_rerun.json", contamination(False, tag="v13 rerun"))
    dirs = RERUN_UTILS.get_result_dirs(benchmark_pattern="_8", skip_existing=True)
    check("rerun skip: a folder _rerun counts", dirs, [])


def test_old_filenames(root: Path) -> None:
    run = new_run(root, "10")
    jdir = run / SUB
    three_slots(jdir, (False, True, True), "old inline", output_id="gpt5_4")
    three_slots(jdir, (True, False, False), "old rerun", rerun=True, output_id="gpt5_4")
    write(jdir / "judgement_multi_runs/judge_output_gpt5_4_run2.json", {"trace": "inline"})
    check("old rerun scores", U.load_judgement(str(run))["contamination"], False)
    check("old rerun counts for skip-existing", RERUN_UTILS.has_contamination_rerun(run), True)
    pending = jdir / "contamination_rerun.pending"
    pending.touch()
    check("failed retry cannot restore old verdict", U.missing_required_judgements(str(run), 0)[0],
          "data_contamination_judge (incomplete rerun)")
    check("failed retry can be resubmitted", RERUN_UTILS.has_contamination_rerun(run), False)
    first = jdir / "judgement_contamination_rerun.json"
    write(first, contamination(False))
    pending.unlink()
    check("new one-slot rerun uses old inline votes", U.load_judgement(str(run))["contamination"], True)
    check("rerun report prefers new name", RERUN_UTILS.find_judge_file(run, first.name), first)
    dest = root / "extract" / run.name
    dest.mkdir(parents=True)
    with patch("utils._try_write_majority_cache", return_value=False) as cache:
        EXTRACT.copy_contamination_artifacts(run, dest, api_keys=[])
        cache.assert_called_once()
    check("viewer gets in-memory majority", json.loads((dest / "judgement_gpt5_4.json").read_text())["contamination"], True)
    check("viewer gets matching legacy trace", json.loads((dest / "judgement_multi_runs/judge_output_gpt5_4_run2.json").read_text()),
          {"trace": "inline"})
    write(first, {**contamination(False), "_meta": {"slot": 1}})
    check("new three-slot rerun cannot reuse old reruns", U.missing_required_judgements(str(run), 0)[0],
          "data_contamination_judge (incomplete three-slot rerun)")
    write(jdir / "judgement_gpt5_4_manual.json", contamination(False))
    check("old override still applies", U.load_judgement(str(run))["contamination"], False)
    write(jdir / "judgement_contamination_manual.json", contamination(True))
    check("new override wins", U.load_judgement(str(run))["contamination"], True)


def test_bash_readers() -> None:
    # Harbor's test.sh reads the folder name from judge_lib.sh with grep.
    out = subprocess.run(["bash", "-c", 'eval "$(grep -m1 \'^JUDGE_RESULTS_SUBDIR=\' "$1")"; echo "$JUDGE_RESULTS_SUBDIR"',
                          "_", str(REPO / "src" / "judges" / "judge_lib.sh")], capture_output=True, text=True, check=True)
    check("bash grep reader", out.stdout.strip(), SUB)


def main() -> None:
    test_constants()
    test_bash_readers()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_legacy_only(root)
        test_folder_only(root)
        test_mixed(root)
        test_folder_slot1_only(root)
        test_folder_without_contamination(root)
        test_incomplete_rerun_raises(root)
        test_extract(root)
        test_rerun_skip(root)
        test_old_filenames(root)
    if FAILURES:
        print(f"\n{len(FAILURES)} failed")
        sys.exit(1)
    print("\nall passed")


if __name__ == "__main__":
    main()
