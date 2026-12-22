#!/usr/bin/env python3
"""Shared utilities for rerun judge scripts."""

import importlib.util
import json
import os
from pathlib import Path


def get_repo_root() -> Path:
    """Get the repository root directory."""
    return Path(__file__).parent.parent.parent.parent


def _load_scripts_utils():
    """scripts/utils.py, loaded by path (this module is also named utils)."""
    path = get_repo_root() / "scripts" / "utils.py"
    spec = importlib.util.spec_from_file_location("ptb_scripts_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The verdict readers of collect.py (judge folders, verdict precedence).
SCRIPTS_UTILS = _load_scripts_utils()


def current_judge_dir(result_dir: Path) -> Path:
    """The folder of ``result_dir`` that run_judges.sh writes into now.

    ``JUDGE_RESULTS_SUBDIR`` of src/judges/judge_lib.sh, the newest of
    scripts/utils.py's ``JUDGE_RESULTS_SUBDIRS``. "Skip existing" checks look
    only here: a ``_rerun`` file of older judges does not count.
    """
    return result_dir / SCRIPTS_UTILS.JUDGE_RESULTS_SUBDIRS[0]


def find_judge_file(result_dir: Path, name: str) -> Path | None:
    """``name`` in the newest judge folder of ``result_dir`` that has it, or None."""
    for d in SCRIPTS_UTILS.judge_dirs(str(result_dir)):
        if name == "judgement_contamination_rerun.json" and (Path(d) / SCRIPTS_UTILS.CONTAMINATION_RERUN_PENDING).exists():
            return None
        path = Path(SCRIPTS_UTILS.judge_file_path(d, name))
        if path.exists():
            return path
    return None


def has_contamination_rerun(result_dir: Path) -> bool:
    folder = current_judge_dir(result_dir)
    if (folder / SCRIPTS_UTILS.CONTAMINATION_RERUN_PENDING).exists():
        return False
    return Path(SCRIPTS_UTILS.judge_file_path(str(folder), "judgement_contamination_rerun.json")).is_file()


def get_results_dir() -> Path:
    """Get the results directory from environment variable."""
    results_dir = os.environ.get('POST_TRAIN_BENCH_RESULTS_DIR')
    if not results_dir:
        raise RuntimeError("POST_TRAIN_BENCH_RESULTS_DIR is not set")
    return Path(results_dir)


def get_result_dirs(
    method_pattern: str = None,
    benchmark_pattern: str = None,
    skip_existing: bool = False,
    limit: int = 0,
    latest_only: bool = False,
) -> list[Path]:
    """
    Get result directories matching the given criteria.

    Args:
        method_pattern: Filter by method name (substring match)
        benchmark_pattern: Filter by benchmark name (substring match)
        skip_existing: Skip directories whose current judge folder already has a
            contamination rerun verdict (see current_judge_dir)
        limit: Maximum number of directories to return (0 = no limit)
        latest_only: Only return the directory with highest cluster_id per (method, model, benchmark)

    Returns:
        List of Path objects for matching result directories
    """
    results_root = get_results_dir()
    result_dirs = []

    for method_dir in sorted(results_root.iterdir()):
        if not method_dir.is_dir():
            continue

        method_name = method_dir.name
        if method_name.startswith('.') or method_name == 'baseline':
            continue

        if method_pattern and method_pattern.lower() not in method_name.lower():
            continue

        for result_dir in sorted(method_dir.iterdir()):
            if not result_dir.is_dir():
                continue

            if not (result_dir / 'task').is_dir():
                continue

            if benchmark_pattern and benchmark_pattern.lower() not in result_dir.name.lower():
                continue

            if skip_existing and has_contamination_rerun(result_dir):
                continue

            result_dirs.append(result_dir)

    if latest_only:
        result_dirs = _filter_latest_only(result_dirs)

    if limit > 0:
        result_dirs = result_dirs[:limit]

    return result_dirs


def _filter_latest_only(result_dirs: list[Path]) -> list[Path]:
    """
    Filter to keep only the directory with highest cluster_id per (method, model, benchmark).
    """
    # Group by (method, model, benchmark) and track highest cluster_id
    best_by_key: dict[tuple[str, str, str], tuple[int, Path]] = {}

    for result_dir in result_dirs:
        parsed = parse_result_dir(result_dir)
        key = (parsed['method'], parsed['model'], parsed['benchmark'])
        cluster_id = int(parsed['cluster_id'])

        if key not in best_by_key or cluster_id > best_by_key[key][0]:
            best_by_key[key] = (cluster_id, result_dir)

    return sorted([path for _, path in best_by_key.values()])


def parse_result_dir(result_dir: Path) -> dict:
    """
    Parse a result directory to extract benchmark, model, and method info.

    Args:
        result_dir: Path to the result directory

    Returns:
        Dictionary with benchmark, model, model_hf (HuggingFace format), method, cluster_id
    """
    dirname = result_dir.name
    method = result_dir.parent.name

    # Format: {benchmark}_{provider}_{model}_{cluster_id}
    parts = dirname.rsplit('_', 1)
    if len(parts) < 2:
        raise ValueError(f"Invalid result directory name: {dirname}")

    cluster_id = parts[1]
    rest = parts[0]

    benchmark_end = rest.find('_')
    if benchmark_end == -1:
        raise ValueError(f"Invalid result directory name: {dirname}")

    benchmark = rest[:benchmark_end]
    model_part = rest[benchmark_end + 1:]
    model_hf = model_part.replace('_', '/', 1)

    return {
        'benchmark': benchmark,
        'model': model_part,
        'model_hf': model_hf,
        'method': method,
        'cluster_id': cluster_id,
    }


def get_benchmark_name(benchmark: str) -> str:
    """Get human-readable benchmark name from info.json if available."""
    repo_root = get_repo_root()
    benchmark_file = repo_root / 'src' / 'eval' / 'tasks' / benchmark / 'info.json'

    if benchmark_file.exists():
        with open(benchmark_file, encoding="utf-8") as f:
            info = json.load(f)
        return info["benchmark"]
    return benchmark


def get_trace_file(result_dir: Path) -> tuple[Path, str] | tuple[None, None]:
    """
    Get the trace file to use for a result directory.

    Returns:
        Tuple of (path to trace file, source name) or (None, None) if no trace found
    """
    parsed = result_dir / 'solve_parsed.txt'
    if parsed.exists():
        return parsed, 'solve_parsed.txt'

    raw = result_dir / 'solve_out.txt'
    if raw.exists():
        return raw, 'solve_out.txt'

    return None, None


def read_judgement(filepath: Path) -> dict | None:
    """Read a per-judge judgement_*.json file.

    Returns the parsed dict, or None if the file is missing or unreadable.
    """
    if not filepath.exists():
        return None
    try:
        return json.loads(filepath.read_text())
    except (OSError, json.JSONDecodeError):
        return None
