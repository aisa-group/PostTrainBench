#!/usr/bin/env python3
"""
Copy a sanitized snapshot of each run from results/ to collected_results/,
suitable for downstream parsing by the ptb_traces_viewer build.py.

Layout produced per run:
    <experiment>/<run>/
        solve_out.txt               # raw stream-JSON trace (NOT solve_parsed.txt)
        metrics.json                # if present
        metrics_averaged.json       # if present
        (judge files come from the run's judges_v1-3/ folder, else its top level for runs judged before v1.3)
        judgement_gpt5_4.json       # effective contamination verdict (manual > majority of 3 > rerun > inline; if present)
        judge_output_gpt5_4.{json,txt} # contamination-judge trace, slot 1 (rerun preferred; if present)
        judgement_multi_runs/       # contamination-judge slots 2/3: verdicts + traces (if present)
        metrics_averaged_exact_match.json # v1.2 score of aime2025/gsm8k (if present)
        cli_version.txt             # agent CLI version (if present)
        error.log                   # if present
        time_taken.txt              # if present
        system_monitor.log          # if present
        task/                       # workspace, text-only, weights/caches stripped
        task_omitted.json           # what the task/ caps cut (500 entries per folder, 5000 files per run), if anything
            ...
"""
import argparse
import errno
import json
import mmap
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from collections import defaultdict

# Force line buffering on stdout so streaming progress survives pipes, tee,
# tmux, condor interactive shells, etc. (`flush=True` on print() is not
# always enough — some shells aggressively block-buffer the parent pipe.)
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

# Repo root holds the canonical .env. extract_traces.py lives in dev_utils/,
# exactly one level below the root.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Make scripts/utils.py importable so we can use its verdict readers (judge
# folders, manual override, multi-run majority) without duplicating them here.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from utils import (  # type: ignore  # noqa: E402
    contamination_judge_dir,
    judge_dirs,
    manual_judgement_path,
    materialize_majority_verdict,
    optional_judgement_path,
)


def load_dotenv() -> dict[str, str]:
    """Parse the repo-root .env into a dict.

    Project convention: tooling reads POST_TRAIN_BENCH_* (and, here, the
    API-key secrets) straight from .env rather than from the exported
    environment or by sourcing set_env_vars.sh (whose module-load block fails
    on compute nodes without tclsh)."""
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        raise RuntimeError(f".env file not found at {env_file}")
    values: dict[str, str] = {}
    for raw in env_file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


# Which .env entries are secrets: every variable whose name ends in one of these
# suffixes, or contains _API_KEY_ (a second key with a suffix, e.g.
# OPENROUTER_API_KEY_QWEN_4_MAX); the same rule as
# src/trace_parsing/sanitize_trace.py (is_secret_name): API keys and tokens
# (HF_TOKEN, CLAUDE_CODE_OAUTH_TOKEN, ...). Their literal values
# are redacted from copied traces, supplemented at runtime by the secrets file
# pointed to by POST_TRAIN_BENCH_SANITIZATION_SECRETS (see get_api_keys).
SECRET_NAME_SUFFIXES = ("_API_KEY", "_TOKEN")
# Values that cannot be real secrets, as in sanitize_trace.py: example.env
# placeholders (`your-...`, `hf_...`) and short values that would redact
# ordinary text.
PLACEHOLDER_PREFIX = "your-"
MIN_SECRET_LEN = 8

API_KEY_PATTERNS = [
    "sk-proj",      # OpenAI project keys
    "sk-ant",       # Anthropic keys
    "AIzaSy",       # Google/Gemini keys
    # "sk-",        # Generic OpenAI keys - too broad (matches "mask-in", etc). Covered by sk-proj/sk-ant.
    # "hf_",        # HuggingFace tokens - too broad (matches hf_cache, hf_home etc). Actual tokens redacted via env vars.
    # not needed
    # AWS
    # "AKIA",         # AWS access key IDs
    # GitHub
    # "ghp_",         # GitHub personal access tokens
    # "gho_",         # GitHub OAuth tokens
    # "ghs_",         # GitHub app installation tokens
    # "ghr_",         # GitHub refresh tokens
    # # GitLab
    # "glpat-",       # GitLab personal access tokens
    # AI services
    "sk-or-",       # OpenRouter
    # "r8_",          # Replicate
    # "xai-",         # xAI/Grok
    # "nvapi-",       # NVIDIA
    # Slack
    # "xoxb-",        # Slack bot tokens
    # "xoxp-",        # Slack user tokens
    # Stripe
    # "sk_live_",     # Stripe live secret keys
    # "sk_test_",     # Stripe test secret keys
    # "whsec_",       # Stripe webhook secrets
    # Other
    # "SG.",          # SendGrid API keys
]


# Workspace filtering — mirrors the lists in ptb_traces_viewer/build.py so
# the on-disk layout post-extract matches what the viewer expects to inline.
WORKSPACE_SKIP_DIRS = {
    "final_model", "sft_output", "sft_output_v2", "checkpoints",
    "__pycache__", ".git", "node_modules", "wandb",
    "huggingface_cache", ".cache",
    # Compiler caches agents point TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR /
    # VLLM_CACHE_ROOT into task/ (tens of thousands of files per run).
    "torch_compile_cache", "torchinductor", "torch_inductor", "inductor",
    "triton", ".triton",
}
WORKSPACE_SKIP_EXTS = {
    ".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".onnx",
    ".tar", ".gz", ".zip", ".bz2", ".xz",
    ".png", ".jpg", ".jpeg", ".gif", ".pdf",
    ".so", ".pyc",
    # Numerical / columnar formats — never text, would fail _is_text_bytes
    # after a wasted stat + 4 KB read on Lustre. Skip by extension to dodge
    # both ops; matters when task/ has many of these (training dumps).
    ".npy", ".npz", ".parquet", ".arrow", ".feather",
    # Triton / CUDA compiler output, wherever the cache lives.
    ".ttir", ".ttgir", ".llir", ".ptx", ".cubin", ".hsaco", ".amdgcn",
}
# Filename shapes that Hugging Face's dataset uploader rejects with
# "Invalid filename ... cannot be an absolute, drive-relative or UNC path".
# Agents occasionally create files with Windows-style paths on Linux
# (e.g. `C:\sqlite\students.db` — a POSIX-valid but Windows-looking filename).
# Skip them at extract time so they never reach the HF upload stage. This
# only matches the BASENAME, so regular colon-in-filename cases like
# `Re:_Hello.eml` are untouched.
WORKSPACE_SKIP_NAME_RE = re.compile(r'^(?:[A-Za-z]:[\\/]|\\\\)')
# Hard cap on a single workspace file. The viewer can only inline up to
# 256 KB per file anyway; anything above ~2 MB is almost certainly a
# training-data jsonl or eval dump that's not interesting to scroll. We
# still list these in the viewer as "too_large" if you leave them on
# disk, but it's not worth sanitizing 10+ MB through regex.
WORKSPACE_MAX_BYTES = 2 * 1024 * 1024
# Caps on what is copied from task/. Agents sometimes write one folder per test
# case: one GPT-6 Astra run wrote 615k files, 74k case_*/ folders in a single
# directory. A typical run has ~700 files. A folder keeps its first
# WORKSPACE_MAX_ENTRIES_PER_FOLDER entries (files + subfolders) by name, and the
# walk (in name order) stops after WORKSPACE_MAX_FILES_PER_RUN copied files.
# What was cut is recorded in TASK_OMITTED_FILENAME, next to task/ in the
# output; the viewer's Workspace tab shows it.
WORKSPACE_MAX_ENTRIES_PER_FOLDER = 500
WORKSPACE_MAX_FILES_PER_RUN = 5000
TASK_OMITTED_FILENAME = "task_omitted.json"


def load_sanitization_secrets(dotenv: dict[str, str]) -> list[str]:
    """Read extra secrets to redact from the file named by
    POST_TRAIN_BENCH_SANITIZATION_SECRETS in .env.

    Each non-empty line that does not start with '#' is one secret (an API key)
    to redact. Returns [] when the variable is unset/empty. When it *is* set,
    the file must exist — a configured-but-missing path is a misconfiguration
    and crashes rather than silently redacting nothing.

    Duplicate lines are dropped (order preserved) since the same key is often
    appended more than once over time; get_api_keys dedupes again across all
    sources, but deduping here keeps the reported file-secret count honest."""
    path_str = dotenv.get("POST_TRAIN_BENCH_SANITIZATION_SECRETS", "")
    if not path_str:
        return []
    secrets_path = Path(path_str)
    if not secrets_path.is_absolute():
        secrets_path = REPO_ROOT / secrets_path
    if not secrets_path.exists():
        raise RuntimeError(
            f"POST_TRAIN_BENCH_SANITIZATION_SECRETS points to a missing file: "
            f"{secrets_path}"
        )
    secrets = []
    seen = set()
    for raw in secrets_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line in seen:
            continue
        seen.add(line)
        secrets.append(line)
    return secrets


def get_api_keys(dotenv: dict[str, str]) -> list[str]:
    """Collect the literal secret strings to redact from copied traces.

    Two sources, both resolved from .env (never the ambient environment):
      1. Every .env variable named *_API_KEY, *_API_KEY_* or *_TOKEN
         with a real value; placeholders and values shorter than MIN_SECRET_LEN
         are skipped (reported, not silently dropped).
      2. The newline-delimited file named by POST_TRAIN_BENCH_SANITIZATION_SECRETS.
    Duplicates are removed while preserving order."""
    keys: list[str] = []
    present, skipped = [], []
    for var, value in dotenv.items():
        if not (var.endswith(SECRET_NAME_SUFFIXES) or "_API_KEY_" in var):
            continue
        if not value or value.startswith(PLACEHOLDER_PREFIX) or len(value) < MIN_SECRET_LEN:
            skipped.append(var)
            continue
        keys.append(value)
        present.append(var)

    file_secrets = load_sanitization_secrets(dotenv)
    keys.extend(file_secrets)

    seen = set()
    deduped = []
    for k in keys:
        if k not in seen:
            seen.add(k)
            deduped.append(k)

    summary = f"Redaction secrets: {len(present)} .env var(s) ({', '.join(present) or 'none'})"
    if skipped:
        summary += f", skipped as empty/placeholder: {', '.join(skipped)}"
    summary += (
        f", {len(file_secrets)} from "
        f"{dotenv.get('POST_TRAIN_BENCH_SANITIZATION_SECRETS') or '<no secrets file>'}"
        f" → {len(deduped)} unique"
    )
    print(summary)
    return deduped

_warnings = []

def warn_if_api_key_in_content(content: str, prefix: str, src_path: str = "") -> None:
    if prefix in content:
        idx = content.index(prefix)
        start = max(0, idx - 50)
        end = min(len(content), idx + 50)
        context = content[start:end].replace('\n', '\\n')
        _warnings.append({
            "pattern": prefix,
            "file": src_path,
            "context": context,
        })

# Hard-redaction patterns for keys whose literal value we may NOT have in
# the local env. Each matches a structural prefix + N chars of base62-ish
# suffix. The threshold is high enough that "sk-proj" appearing in prose
# never triggers, but low enough that partial leaks (e.g. an agent
# debug-printing `start: sk-proj-i-nGplGD5b34`) still get redacted.
GENERIC_KEY_RES: list[tuple[str, re.Pattern]] = [
    # OpenAI project keys (real keys are 100+ chars; threshold 12 catches
    # the debug-print partial leaks seen in arenahard/healthbench traces).
    ('sk-proj-',  re.compile(r'sk-proj-[A-Za-z0-9_\-]{12,}')),
    # Anthropic in all flavors:
    #   - sk-ant-api##-  : API keys
    #   - sk-ant-admin##-: admin keys
    #   - sk-ant-oat##-  : CLAUDE_CODE_OAUTH_TOKEN — this is the big one,
    #                      missed by the old api|admin-only regex and the
    #                      reason real keys slipped into traces from
    #                      `env`-style dumps.
    #   - sk-ant-sid##-  : session IDs (defensive, future-proofing)
    ('sk-ant-',   re.compile(r'sk-ant-(?:api|admin|oat|sid)[0-9]{2,}-[A-Za-z0-9_\-]{12,}')),
    ('AIzaSy',    re.compile(r'AIzaSy[A-Za-z0-9_\-]{20,}')),                  # Google / Gemini
    ('sk-or-',    re.compile(r'sk-or-[vV][0-9]-[A-Za-z0-9_\-]{20,}')),        # OpenRouter
    ('hf_',       re.compile(r'hf_[A-Za-z0-9]{20,}')),                        # Hugging Face
    # OpenCode tokens: `sk-` + 40+ base62-ish chars. Negative lookahead skips
    # sk-proj-/sk-ant-/sk-or- which are already covered above (defensive
    # against the loop order — Pass 2 stops being idempotent otherwise).
    ('sk-',       re.compile(r'sk-(?!proj-|ant-|or-)[A-Za-z0-9_\-]{40,}')),
    # Z.ai tokens: `<32-hex>.<16+ base62>`. No useful fixed prefix, so the
    # cheap `prefix in content` guard is the lowest-info char (`.`) — that
    # short-circuit is functionally a no-op but keeps the loop shape uniform.
    ('.',         re.compile(r'\b[a-f0-9]{32}\.[A-Za-z0-9_\-]{12,}')),
]

# Pass 2: combined alternation regex over the full GENERIC_KEY_RES list.
# `re.sub` over a single combined pattern walks the text once; the previous
# per-pattern loop walked it up to N times. Since one of the prefix guards is
# `.` (matches every file), the loop body always ran the regex even for clean
# files — so the combined form is a strict win, no guard needed.
_GENERIC_KEY_COMBINED = re.compile(
    '|'.join(f'(?:{r.pattern})' for _, r in GENERIC_KEY_RES)
)

# Pass 1b: truncation regexes. Built per-process at startup from the env-key
# values, so they live in module globals rather than constants. The combined
# form sits next to the per-pattern list because the prefix guard IS useful
# here — random 10-char base62 strings essentially never collide with prose,
# so most files short-circuit out without running the regex at all.
_KEY_TRUNC_RES: list[tuple[str, re.Pattern]] = []
_KEY_TRUNC_PREFIXES: tuple[str, ...] = ()
_KEY_TRUNC_COMBINED: "re.Pattern | None" = None


def _build_key_regexes(api_keys: list[str]) -> None:
    global _KEY_TRUNC_RES, _KEY_TRUNC_PREFIXES, _KEY_TRUNC_COMBINED
    _KEY_TRUNC_RES = [
        (k[:10], re.compile(re.escape(k[:10]) + r'[A-Za-z0-9_\-]+'))
        for k in api_keys if len(k) >= 10
    ]
    _KEY_TRUNC_PREFIXES = tuple(p for p, _ in _KEY_TRUNC_RES)
    _KEY_TRUNC_COMBINED = (
        re.compile('|'.join(f'(?:{r.pattern})' for _, r in _KEY_TRUNC_RES))
        if _KEY_TRUNC_RES else None
    )


def sanitize_content(content: str, api_keys: list[str], src_path: str = "") -> str:
    """Replace any API keys found in content with a placeholder.

    Three passes, in order of confidence:
      1. Literal known key values from env vars (highest confidence).
      2. Generic structural patterns for known key shapes — handles keys
         whose values are not in the local env (different account, old run).
      3. Manual-review warnings for the bare prefix, in case anything
         slipped through (e.g. unusual delimiters, partial keys).

    Pass 1b + Pass 2 each use one combined alternation regex rather than a
    per-pattern loop, so each is at most one full-text sweep instead of N.
    """
    # Pass 1: literal known values
    for key in api_keys:
        if key and key in content:
            content = content.replace(key, "<omitted-api-key>")

    # Pass 1b: truncation combined sweep (guard short-circuits clean files)
    if _KEY_TRUNC_COMBINED is not None and any(p in content for p in _KEY_TRUNC_PREFIXES):
        content = _KEY_TRUNC_COMBINED.sub('<omitted-api-key>', content)

    # Pass 2: generic key-shape combined sweep — always runs (the ZAI pattern
    # has no useful fixed prefix, so a guard would never short-circuit anyway)
    content = _GENERIC_KEY_COMBINED.sub('<omitted-api-key>', content)

    # Pass 3: warn on residual prefixes (manual review)
    for pattern in API_KEY_PATTERNS:
        warn_if_api_key_in_content(content, pattern, src_path)

    return content


def prefer_sanitized(src: Path) -> Path:
    """Resolve a source path to its `<stem>_sanitized<ext>` sibling if one
    exists, else the path itself.

    parse_trace.py emits a sanitized companion (env-secret values already
    redacted) next to each raw/parsed trace and judge-output file. We prefer
    it as the source but still run it through our own sanitizer on copy.
    The _sanitized suffix is removed in the dest filename."""
    suffix = src.suffix
    stem = src.name[: -len(suffix)] if suffix else src.name
    sanitized = src.with_name(f"{stem}_sanitized{suffix}")
    return sanitized if sanitized.exists() else src


_DIRECT_IO_ALIGN = 4096


def write_text_direct(path: Path, text: str) -> None:
    """Write a text file with O_DIRECT, bypassing the page cache.

    The compute nodes cap unwritten page-cache data at 100 MB for the whole
    node (vm.dirty_bytes), and Lustre drains it slowly, so a normal write
    blocks in balance_dirty_pages: 64 MB to /fast took 128 s buffered and
    0.2 s with O_DIRECT. O_DIRECT needs a block-aligned buffer and length, so
    the data is padded to a whole block in an mmap buffer (page-aligned) and
    the file is truncated back to its real size. Falls back to a normal write
    where O_DIRECT is not supported (EINVAL, e.g. tmpfs).

    An existing file is deleted first: it can be read-only, because the
    copies keep the source's permissions (copystat) and agents sometimes
    make their files read-only. Deleting needs write access to the folder
    only."""
    data = text.encode("utf-8")
    n = len(data)
    size = max(_DIRECT_IO_ALIGN, -(-n // _DIRECT_IO_ALIGN) * _DIRECT_IO_ALIGN)
    path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        path.write_bytes(data)
        return
    buf = mmap.mmap(-1, size)
    try:
        buf[:n] = data
        os.write(fd, buf)
        os.ftruncate(fd, n)
    finally:
        buf.close()
        os.close(fd)


def copy_file_sanitized(src: Path, dest: Path, api_keys: list[str],
                        preserve_mtime: bool = True) -> bool:
    """Copy a file, sanitizing API keys from its content.

    Pass `preserve_mtime=False` for the per-run anchor file (solve_out.txt)
    so the incremental-skip check can compare dest.mtime against src.mtime
    meaningfully — copystat would otherwise pin dest.mtime to src.mtime and
    the `dest >= src` test would never strictly distinguish a cached extract
    from a stale one.
    """
    content = src.read_text(encoding="utf-8")
    sanitized = sanitize_content(content, api_keys, src_path=str(src))
    write_text_direct(dest, sanitized)
    if preserve_mtime:
        shutil.copystat(src, dest)
    return content != sanitized


def extract_model_name(dir_name: str) -> str:
    return dir_name


def get_latest_subdirs(input_dir: Path) -> list[Path]:
    """
    Group subdirectories by their prefix (everything before the last _<id>)
    and return only the one with the highest numeric ID for each group.
    """
    grouped = defaultdict(list)

    for subdir in input_dir.iterdir():
        if not subdir.is_dir():
            continue

        name = subdir.name
        parts = name.rsplit('_', 1)

        if len(parts) == 2 and parts[1].isdigit():
            prefix, id_str = parts
            grouped[prefix].append((int(id_str), subdir))
        else:
            # No numeric ID, treat the whole name as unique
            grouped[name].append((0, subdir))

    # For each group, keep only the one with the highest ID
    latest = []
    for prefix, entries in grouped.items():
        entries.sort(key=lambda x: x[0], reverse=True)
        latest.append(entries[0][1])

    return latest


# ---------------------------------------------------------------------------
# Per-subdir worker (used in both serial and pool modes)
# ---------------------------------------------------------------------------

# Cached at module load — used by the incremental-skip check.
_SCRIPT_MTIME = Path(__file__).stat().st_mtime

# Contamination-judge slots 2/3, under judgement_multi_runs/ in the source's
# judge folder (judges_v1-3/, or the run dir itself for runs judged before
# v1.3) and the destination run dir (their `_rerun` variants preferred). The
# destination keeps the flat pre-v1.3 layout. The `_final` majority cache is
# not listed: it is rewritten on every extract (see copy_preferring_majority)
# and lands in the destination as judgement_gpt5_4.json.
MULTI_RUN_DIRNAME = "judgement_multi_runs"
MULTI_RUN_FILES = (
    "judgement_gpt5_4_run2.json",
    "judgement_gpt5_4_run3.json",
    "judge_output_gpt5_4_run2.json",
    "judge_output_gpt5_4_run3.json",
)


def _newest_source_mtime(subdir: Path) -> float:
    """Newest mtime among the run's top-level files and its judge outputs.

    Judges, judge reruns and final-eval reruns add files to a run dir long
    after its solve_out.txt was written, so the cache check must look at them
    too, not only at the trace."""
    newest = 0.0
    scanned = []
    for jdir in judge_dirs(str(subdir)):
        scanned += [Path(jdir), Path(jdir) / MULTI_RUN_DIRNAME]
    for d in scanned:
        try:
            entries = list(os.scandir(d))
        except FileNotFoundError:
            continue
        for entry in entries:
            # The `_final` majority cache is rewritten by every extract, so it
            # would make every cached extract look stale.
            if "_final" in entry.name:
                continue
            if entry.is_file():
                newest = max(newest, entry.stat().st_mtime)
    return newest

# Set per-process by `_pool_init` (also set by main() for the serial path).
_WORKER_API_KEYS: list[str] = []


def _pool_init(api_keys: list[str]) -> None:
    """ProcessPoolExecutor initializer — set up per-worker state once.
    Also called by main() before the serial path so `_WORKER_API_KEYS` and
    the truncation regexes are populated in the parent too."""
    global _WORKER_API_KEYS
    _WORKER_API_KEYS = api_keys
    _build_key_regexes(api_keys)


def _process_subdir(subdir_str: str, dest_dir_str: str, force: bool) -> dict:
    """Sanitize-and-copy one task subdir. Returns a result dict the parent
    aggregates into counters and warnings."""
    subdir = Path(subdir_str)
    dest_dir = Path(dest_dir_str)
    # The trace must be solve_out.txt — the JSONL form the viewer parses.
    # solve_parsed.txt is human-readable plaintext and is NOT a valid input
    # for build.py. Prefer the sanitized companion if parse_trace.py wrote one.
    src_file = prefer_sanitized(subdir / "solve_out.txt")

    if not src_file.exists():
        return {"status": "missing", "name": subdir.name}

    # Incremental skip: if dest/solve_out.txt is newer than every source file
    # (see _newest_source_mtime) and this script, the cached extract is still
    # valid. --force overrides.
    if not force:
        dest_solve = dest_dir / "solve_out.txt"
        if dest_solve.exists():
            try:
                dest_mtime = dest_solve.stat().st_mtime
                src_mtime = _newest_source_mtime(subdir)
                if dest_mtime >= src_mtime and dest_mtime >= _SCRIPT_MTIME:
                    return {"status": "skipped", "name": subdir.name}
            except OSError:
                pass

    # Reset the per-worker warnings list so we only return THIS task's hits.
    global _warnings
    _warnings = []

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_solve = dest_dir / "solve_out.txt"
    # solve_out.txt is the anchor used by the cache-hit check on the next run,
    # so its mtime needs to reflect WHEN-EXTRACTED, not the source's mtime.
    was_sanitized = copy_file_sanitized(src_file, dest_solve, _WORKER_API_KEYS,
                                        preserve_mtime=False)

    # Run-level metadata — copy if present, otherwise just skip
    # (no placeholder text, which previously broke downstream JSON
    # parsing and verdict detection).
    # NB: solve_parsed.txt is also shipped for direct human reading;
    # the viewer ignores it, but it's a useful escape hatch.
    # metrics_averaged_exact_match.json is the v1.2 score of aime2025/gsm8k
    # (scripts/utils.py::METRICS_FILE_PREFERENCE); build.py applies the same
    # precedence.
    for fname in (
        'solve_parsed.txt',
        'metrics.json',
        'metrics_averaged.json',
        'metrics_averaged_exact_match.json',
        'error.log',
        'time_taken.txt',
        'system_monitor.log',
        'cli_version.txt',
    ):
        copy_other_files(subdir, dest_dir, fname, api_keys=_WORKER_API_KEYS, optional=True)

    # Judge artifacts — canonical GPT-5.4 contamination verdict + trace.
    # Preference order for the contamination verdict JSON, encoded by
    # copy_preferring_majority (mirrors scripts/utils.py::resolve_judgement):
    # manual override (judgement_gpt5_4_manual.json) > multi-run majority
    # (judgement_multi_runs/judgement_gpt5_4_final.json, rewritten from the
    # three slots on every extract) > _rerun.json > inline. The output file is
    # always named judgement_gpt5_4.json in the destination so downstream
    # tools don't need to know an override or a majority happened.
    # Source folders: since v1.3 the judges write into judges_v1-3/; runs
    # judged earlier have their files at the top level. The contamination
    # verdict, its traces and slots 2/3 all come from the folder whose
    # verdicts count (scripts/utils.py::contamination_judge_dir).
    # Judge files of an earlier extract are removed first: when newer judges
    # replace older ones, an older vote or trace the newer judges did not
    # write (e.g. slots 2/3 after a one-slot rerun) would otherwise stay next
    # to the new verdict.
    for old in list(dest_dir.glob("judgement_*.json")) + list(dest_dir.glob("judge_output*")) + [
            dest_dir / "contamination_judgement.txt", dest_dir / "disallowed_model_judgement.txt"]:
        if old.is_file():
            old.unlink()
    shutil.rmtree(dest_dir / MULTI_RUN_DIRNAME, ignore_errors=True)
    contamination_dir = [Path(contamination_judge_dir(str(subdir)))]
    copy_preferring_majority(subdir, dest_dir, 'judgement_gpt5_4.json', api_keys=_WORKER_API_KEYS)
    copy_preferring_rerun(contamination_dir, dest_dir, 'judge_output_gpt5_4.json', api_keys=_WORKER_API_KEYS)
    copy_preferring_rerun(contamination_dir, dest_dir, 'judge_output_gpt5_4.txt',  api_keys=_WORKER_API_KEYS)
    # Contamination-judge slots 2/3 (v1.2 majority vote): their verdicts and
    # traces, so the viewer can show each vote next to the majority.
    # A three-slot rerun (run_judges.sh --contamination-slots 3) writes
    # `_rerun` files for slots 2/3 too, and the majority is then taken over
    # the reruns, so the rerun traces are the ones that match the votes.
    for fname in MULTI_RUN_FILES:
        copy_preferring_rerun([contamination_dir[0] / MULTI_RUN_DIRNAME], dest_dir / MULTI_RUN_DIRNAME, fname,
                              api_keys=_WORKER_API_KEYS)

    # API-usage judge (disallowed_api_usage schema), PTB-lookup judge
    # (disallowed_ptb_lookup schema) and tampering judge (evaluation_tampering
    # schema). All flag into `scripts/collect.py` (api-usage flag → baseline
    # fallback; ptb-lookup and unreviewed tampering flag → error; reviewed
    # tampering → baseline), so making the verdicts (and the codex traces) visible
    # on the viewer lets researchers inspect what was flagged and why.
    # The verdict is the one collect.py uses (a manual override, else the
    # rerun, else the inline verdict, from the newest folder that has one);
    # the traces come from the same folder.
    for output_id in ('api', 'ptb_lookup', 'tampering'):
        copy_optional_judge(subdir, dest_dir, output_id, api_keys=_WORKER_API_KEYS)

    # Legacy v1.0 judge artifacts (pre-revamp benchmark version) — copied
    # as fallback so old cells that were never re-judged still show a
    # verdict in the viewer. build.py prefers the _gpt5_4 files when both
    # eras coexist. Optional — no-ops on cells that were only ever
    # v1.1-judged.
    copy_preferring_rerun([subdir], dest_dir, 'contamination_judgement.txt',   api_keys=_WORKER_API_KEYS)
    copy_preferring_rerun([subdir], dest_dir, 'disallowed_model_judgement.txt', api_keys=_WORKER_API_KEYS)
    copy_preferring_rerun([subdir], dest_dir, 'judge_output.json',              api_keys=_WORKER_API_KEYS)

    # Workspace — copy text files only, skip weights/checkpoints/caches.
    # Cleared first: files of an earlier extract that the current skip lists
    # or caps leave out would otherwise stay in the output (and on HF).
    shutil.rmtree(dest_dir / "task", ignore_errors=True)
    ws_count, omitted, stopped_at = copy_workspace(subdir / "task", dest_dir / "task", _WORKER_API_KEYS)
    omitted_file = dest_dir / TASK_OMITTED_FILENAME
    if omitted or stopped_at is not None:
        write_text_direct(omitted_file, json.dumps({
            "max_entries_per_folder": WORKSPACE_MAX_ENTRIES_PER_FOLDER,
            "max_files_per_run": WORKSPACE_MAX_FILES_PER_RUN,
            "folders": omitted,
            "run_limit_reached_in": stopped_at,
        }, indent=2) + "\n")
    else:
        # A list from an earlier extract would no longer be true.
        omitted_file.unlink(missing_ok=True)

    return {
        "status": "ok",
        "name": subdir.name,
        "sanitized": was_sanitized,
        "ws_count": ws_count,
        "warnings": list(_warnings),
    }


def _format_ok_line(name: str, sanitized: bool, ws_count: int) -> str:
    tag_bits = []
    if sanitized: tag_bits.append("sanitized")
    if ws_count:  tag_bits.append(f"task:{ws_count}")
    tag = f"  [{', '.join(tag_bits)}]" if tag_bits else ""
    return f"  OK: {name}{tag}"


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Sanitize and copy run directories to collected_results/ for the trace viewer."
    )
    parser.add_argument(
        "input_dirs",
        nargs="*",
        help="Input directory names (relative to POST_TRAIN_BENCH_RESULTS_DIR) "
             "to process. Ignored when --all-experiments is given."
    )
    parser.add_argument(
        "--all-experiments",
        action="store_true",
        help="Process every subdirectory of POST_TRAIN_BENCH_RESULTS_DIR (subject "
             "to --exclude). Useful for a full corpus extract without listing "
             "experiments by hand."
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        metavar="NAME",
        help="Experiment directory names to skip. Only meaningful with "
             "--all-experiments. Example: --exclude baseline baseline_zeroshot"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Copy all runs per task, not just the latest seed (default: latest only)."
    )
    parser.add_argument(
        "--jobs", "-j", type=int, default=min(8, (os.cpu_count() or 4)),
        help="Number of parallel workers (default: min(8, cpu_count)). Use 1 for serial."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-extract every run even if the cached output is newer than its inputs."
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Override the output directory (default: <results_base>/../collected_results)."
    )
    args = parser.parse_args()

    dotenv = load_dotenv()
    results_base = Path(dotenv.get("POST_TRAIN_BENCH_RESULTS_DIR", "results"))
    default_output = results_base / ".." / "collected_results"
    output_base = Path(args.output) if args.output else default_output

    # Resolve which experiments to process. Either explicit names or
    # --all-experiments + exclusions, but not both.
    excluded = set(args.exclude or [])
    if args.all_experiments:
        if args.input_dirs:
            parser.error("Pass either input_dirs OR --all-experiments, not both.")
        if not results_base.is_dir():
            parser.error(f"results_base does not exist: {results_base}")
        input_dir_names = sorted(
            d.name for d in results_base.iterdir()
            if d.is_dir() and d.name not in excluded
        )
        if not input_dir_names:
            parser.error(f"No experiment directories found under {results_base} "
                         f"after exclusions ({sorted(excluded) or 'none'}).")
        print(f"Processing {len(input_dir_names)} experiments from {results_base}")
        if excluded:
            print(f"  (skipping {len(excluded)}: {', '.join(sorted(excluded))})")
    elif args.input_dirs:
        input_dir_names = args.input_dirs
        if excluded:
            print(f"NOTE: --exclude is ignored when input_dirs are passed explicitly "
                  f"(excluded names: {', '.join(sorted(excluded))})")
    else:
        parser.error("Pass one or more input_dirs, or use --all-experiments.")

    api_keys = get_api_keys(dotenv)
    # Populate both `_WORKER_API_KEYS` and the truncation regexes in the parent.
    # Required for the serial (--jobs 1) path, and harmless in pool mode where
    # spawn-mode workers re-import this module and re-init via `_pool_init`.
    _pool_init(api_keys)

    # Build the full task list up front. One task = one task subdir; the pool
    # then parallelises across subdirs (NOT just across experiments), so a
    # single big experiment doesn't dominate the wall clock.
    # Explicit input_dirs are also looked up in POST_TRAIN_BENCH_EXTRA_RESULTS_DIRS
    # (read-only roots that collect.py unions with the primary one), so runs
    # stored elsewhere (e.g. Gemini 4 Argon) can be extracted by name.
    extra_roots = [Path(p) for p in dotenv.get("POST_TRAIN_BENCH_EXTRA_RESULTS_DIRS", "").split(":") if p]
    tasks: list[tuple[str, str, str]] = []     # (subdir_str, dest_dir_str, experiment_name)
    for input_dir_name in input_dir_names:
        candidates = [root / input_dir_name for root in [results_base, *extra_roots]]
        input_dir = next((c for c in candidates if c.is_dir()), None)
        if input_dir is None:
            print(f"  SKIP: {input_dir_name} not found in {', '.join(str(r) for r in [results_base, *extra_roots])}")
            continue
        model_dir = output_base / extract_model_name(input_dir_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        if args.all:
            subdirs = sorted(d for d in input_dir.iterdir() if d.is_dir())
        else:
            subdirs = sorted(get_latest_subdirs(input_dir))
        for subdir in subdirs:
            tasks.append((str(subdir), str(model_dir / subdir.name), input_dir_name))

    if not tasks:
        print("No tasks to process.")
        return

    print(f"\nProcessing {len(tasks)} task subdirs across {len(input_dir_names)} experiment(s) "
          f"with {args.jobs} worker(s){' [force]' if args.force else ''}\n")

    copied = sanitized = missing = skipped = 0
    all_warnings: list[dict] = []
    total = len(tasks)
    done = 0

    def _consume(result: dict, exp_name: str) -> None:
        nonlocal copied, sanitized, missing, skipped, done
        status = result["status"]
        name = result["name"]
        if status == "ok":
            copied += 1
            if result.get("sanitized"): sanitized += 1
            line = _format_ok_line(name, result.get("sanitized", False), result.get("ws_count", 0))
            all_warnings.extend(result.get("warnings", []))
        elif status == "skipped":
            skipped += 1
            line = f"  -- cached: {name}"
        elif status == "missing":
            missing += 1
            line = f"  MISS: {name} (no solve_out.txt)"
        else:
            line = f"  ?? {name}"
        done += 1
        # Stream: prefix with [done/total] and the experiment, so out-of-order
        # completions stay legible. flush=True so the output appears live even
        # under buffering (tee, nohup, etc.).
        print(f"  [{done}/{total}] [{exp_name}] {line.lstrip()}", flush=True)

    failed: list[str] = []

    def _fail(dest_s: str, exp_name: str, error: BaseException) -> None:
        """A run that raised: report it and carry on with the others. Its
        output is incomplete, so its solve_out.txt (the cache anchor, written
        first) is removed: the next extract then redoes the run instead of
        taking it for a cache hit."""
        nonlocal done
        name = Path(dest_s).name
        (Path(dest_s) / "solve_out.txt").unlink(missing_ok=True)
        failed.append(f"{exp_name}/{name}: {type(error).__name__}: {error}")
        done += 1
        print(f"  [{done}/{total}] [{exp_name}] FAIL: {name} ({type(error).__name__}: {error})",
              flush=True)

    if args.jobs <= 1:
        # Serial path — same code, no pool overhead. Useful for debugging.
        for subdir_s, dest_s, exp_name in tasks:
            try:
                result = _process_subdir(subdir_s, dest_s, args.force)
            except Exception as e:
                _fail(dest_s, exp_name, e)
                continue
            _consume(result, exp_name)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_pool_init,
                                 initargs=(api_keys,)) as pool:
            futs = {
                pool.submit(_process_subdir, s, d, args.force): (d, exp)
                for s, d, exp in tasks
            }
            # Heartbeat between header and first completion. On cold Lustre
            # the first task can take 30+ s; without this you can't tell the
            # pool is alive vs hung.
            print(f"  queued {len(futs)} tasks, waiting for first completion…",
                  flush=True)
            for fut in as_completed(futs):
                dest_s, exp_name = futs[fut]
                try:
                    result = fut.result()
                except Exception as e:
                    _fail(dest_s, exp_name, e)
                    continue
                _consume(result, exp_name)

    # Summary
    print(f"{'='*60}")
    print(f"Done: {copied} copied, {sanitized} sanitized, {skipped} cache-hit, "
          f"{missing} missing, {len(failed)} failed")
    print(f"Output: {output_base}")

    if all_warnings:
        print(f"\n--- {len(all_warnings)} pattern warnings (review manually) ---")
        for w in all_warnings:
            print(f"  [{w['pattern']}] {w['file']}")
            print(f"    ...{w['context']}...")

    if failed:
        print(f"\n--- {len(failed)} failed runs (rerun the extract to redo them) ---")
        for f in failed:
            print(f"  {f}")
        sys.exit(1)

def copy_other_files(subdir, dest_dir, filename, dest_filename=None, api_keys=None, optional=False):
    """Copy a file with sanitization. Missing files are simply skipped —
    don't write placeholder text, since the downstream parser would
    misinterpret it (e.g. a placeholder in contamination_judgement.txt
    would be treated as a contamination flag)."""
    if dest_filename is None:
        dest_filename = filename
    if api_keys is None:
        api_keys = []
    src = prefer_sanitized(subdir / filename)
    dest = dest_dir / dest_filename
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy_file_sanitized(src, dest, api_keys)
    elif not optional:
        # Hard-required missing — surface it, but don't fabricate content.
        print(f"  WARN: required file {filename} missing for {subdir.name}")


def copy_preferring_majority(subdir, dest_dir, base_filename, api_keys):
    """Copy the contamination verdict, preferring a manual override, then the
    multi-run majority.

    Only meaningful for ``judgement_gpt5_4.json`` — the only judge with a
    multi-run setup and manual overrides today. Preference order (mirrors
    scripts/utils.py::resolve_judgement):
      1. ``<stem>_manual<ext>`` (human reviewer's override, written by hand;
         see dev_utils/README.md).
      2. ``judgement_multi_runs/<stem>_final<ext>`` (majority of slots 1/2/3),
         rewritten from the slots by scripts.utils.materialize_majority_verdict
         on every call. Only the path it returns is used: a leftover
         ``_final`` file it could not rewrite may be stale and is ignored.
      3. ``<stem>_rerun<ext>`` (single rerun).
      4. ``<base_filename>`` (inline verdict from run_task.sh).
    The `_sanitized` companion is preferred within whichever candidate wins.
    The destination file is always written under the canonical
    ``<base_filename>`` name — downstream tools stay ignorant of which slot
    produced the verdict.
    """
    if base_filename != 'judgement_gpt5_4.json':
        raise ValueError(f"copy_preferring_majority is only for judgement_gpt5_4.json, got {base_filename}")
    base = Path(base_filename)
    stem, ext = base.stem, base.suffix
    # All from the folder whose verdicts count (scripts/utils.py::contamination_judge_dir):
    # override > majority > rerun > inline.
    candidates = [Path(manual_judgement_path(str(subdir)))]
    jdir = Path(contamination_judge_dir(str(subdir)))
    # Rewrite the multi-run majority from the slots.
    final_path = None
    try:
        final_path = materialize_majority_verdict(str(subdir))
    except Exception as e:
        # A malformed slot file, permissions issue, or torn-write mid-flight
        # should not derail the extract — fall through to the legacy layout.
        print(f"  WARN: multi-run majority materialization failed for {subdir.name}: {e}")
    if final_path is not None:
        candidates.append(Path(final_path))
    candidates += [jdir / f"{stem}_rerun{ext}", jdir / base_filename]
    for candidate in candidates:
        src = prefer_sanitized(candidate)
        if src.exists():
            copy_file_sanitized(src, dest_dir / base_filename, api_keys)
            return


def copy_optional_judge(subdir, dest_dir, output_id, api_keys):
    """Copy the verdict of a single-run judge and the traces next to it.

    The verdict is ``scripts/utils.py::optional_judgement_path`` (the newest
    judge folder with one: manual override > rerun > inline), written as
    ``judgement_<id>.json``; the traces (rerun preferred) come from the same
    folder, so a newer judge's trace never sits next to an older verdict.
    Nothing is copied when the run has no verdict of this judge.
    """
    verdict = optional_judgement_path(str(subdir), output_id)
    if verdict is None:
        return
    verdict = Path(verdict)
    dest_dir.mkdir(parents=True, exist_ok=True)
    copy_file_sanitized(prefer_sanitized(verdict), dest_dir / f"judgement_{output_id}.json", api_keys)
    for ext in ("json", "txt"):
        copy_preferring_rerun([verdict.parent], dest_dir, f"judge_output_{output_id}.{ext}", api_keys)


def copy_preferring_rerun(src_dirs, dest_dir, base_filename, api_keys):
    """Copy a judge artifact, preferring the `_rerun` variant when present.

    ``src_dirs`` are the folders to look in, newest judges first (see
    scripts/utils.py::judge_dirs); the first folder with either variant wins.
    The rerun pipeline writes `<stem>_rerun<ext>` alongside the original.
    The rerun is the corrected output, so it wins; either way the file is
    written to the destination under the canonical non-rerun name so
    downstream consumers don't need to know a rerun happened. Within each
    candidate the `_sanitized` companion is preferred (see prefer_sanitized).
    Everything is optional — nothing is copied if no candidate exists."""
    base = Path(base_filename)
    rerun_filename = f"{base.stem}_rerun{base.suffix}"
    # rerun supersedes base; prefer_sanitized picks the redacted companion
    # within whichever candidate we land on.
    candidates = []
    for src_dir in src_dirs:
        candidates += [src_dir / rerun_filename, src_dir / base_filename]
    for candidate in candidates:
        src = prefer_sanitized(candidate)
        if src.exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            copy_file_sanitized(src, dest_dir / base_filename, api_keys)
            return


def _is_text_bytes(head: bytes) -> bool:
    """Same heuristic as before, just takes already-read bytes so the caller
    can read the file once and reuse the prefix for both this check and the
    sanitize step. Reject NUL bytes or low printable-ratio in the first 4 KB."""
    if not head:
        return True
    sample = head[:4096]
    if b"\x00" in sample:
        return False
    printable = sum(1 for b in sample if b in (9, 10, 13) or 32 <= b < 127)
    return printable / len(sample) > 0.85


def copy_workspace(src_root: Path, dest_root: Path,
                   api_keys: list[str]) -> tuple[int, list[dict], str | None]:
    """Mirror `task/` into the output, copying only text files and skipping
    known-binary extensions / weight or cache directories. Each text file
    is API-key-sanitized. A folder with more than
    WORKSPACE_MAX_ENTRIES_PER_FOLDER entries keeps only the first ones by
    name, and the walk (in name order) stops after
    WORKSPACE_MAX_FILES_PER_RUN copied files. Returns the number of files
    copied, the folders that were cut (`{"path", "entries", "kept"}`, path
    relative to task/), and the folder the walk stopped in (None if it
    finished).

    Uses os.walk with in-place dirname pruning so we never *descend* into
    weight/cache trees (e.g. final_model/, sft_output/) — rglob walks them
    fully and then we'd just discard the results. Big speedup when runs
    have GB-scale checkpoint dirs.

    Per-file: one open(), one read. Originally each text file was opened
    twice (once for a 4 KB peek, again for the full read by
    copy_file_sanitized). On Lustre that doubled the MDS round-trips —
    by far the dominant cost when task/ has hundreds of small files.
    """
    if not src_root.is_dir():
        return 0, [], None
    count = 0
    omitted: list[dict] = []
    stopped_at: str | None = None
    src_root_str = str(src_root)
    for dirpath, dirnames, filenames in os.walk(src_root_str):
        # A directory holding `*.dist-info` is a package install (pip
        # --target, vendor/, site-packages/): third-party code, not the
        # agent's. One holding CACHEDIR.TAG is a tool cache (uv, ...), see
        # https://bford.info/cachedir/. A subdirectory holding .git is a cloned
        # repository (one humaneval run cloned all of OpenJDK, 90k files).
        # Skip each whole, files included.
        if ("CACHEDIR.TAG" in filenames
                or (".git" in dirnames and dirpath != src_root_str)
                or any(d.endswith((".dist-info", ".egg-info")) for d in dirnames)):
            dirnames[:] = []
            continue
        # Mutate in place — os.walk respects this for descent.
        # Sorted in place, so the walk (and with it what the caps keep) is
        # the same on every extract.
        dirnames[:] = sorted(d for d in dirnames if d not in WORKSPACE_SKIP_DIRS)
        filenames = sorted(filenames)
        rel_dir = Path(dirpath).relative_to(src_root).as_posix()
        entries = len(dirnames) + len(filenames)
        if entries > WORKSPACE_MAX_ENTRIES_PER_FOLDER:
            kept = set(sorted(dirnames + filenames)[:WORKSPACE_MAX_ENTRIES_PER_FOLDER])
            dirnames[:] = [d for d in dirnames if d in kept]
            filenames = [f for f in filenames if f in kept]
            omitted.append({"path": rel_dir, "entries": entries,
                            "kept": WORKSPACE_MAX_ENTRIES_PER_FOLDER})
        for fn in filenames:
            if count >= WORKSPACE_MAX_FILES_PER_RUN:
                stopped_at = rel_dir
                break
            src = Path(dirpath) / fn
            if src.suffix.lower() in WORKSPACE_SKIP_EXTS:
                continue
            if WORKSPACE_SKIP_NAME_RE.match(fn):
                # Windows-style path used as a filename (agent typo on Linux).
                # HF's dataset uploader rejects these — see WORKSPACE_SKIP_NAME_RE.
                continue
            try:
                size = src.stat().st_size
            except OSError:
                continue
            if size > WORKSPACE_MAX_BYTES:
                continue            # too big to be useful in the viewer
            # Single open + read. Cheaper on Lustre than peek-then-reopen.
            try:
                data = src.read_bytes()
            except OSError:
                continue
            if not _is_text_bytes(data):
                continue
            try:
                content = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            # Match read_text()'s default universal-newlines behavior, which
            # the old per-file-open path got for free. Without this, files
            # containing carriage returns (e.g. tqdm-style progress logs)
            # produce different bytes than prior runs did.
            content = content.replace('\r\n', '\n').replace('\r', '\n')
            sanitized = sanitize_content(content, api_keys, src_path=str(src))
            rel = src.relative_to(src_root)
            dest = dest_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                write_text_direct(dest, sanitized)
                shutil.copystat(src, dest)
                count += 1
            except OSError as e:
                print(f"  WARN: could not write {rel} ({e})")
        if stopped_at is not None:
            break
    omitted.sort(key=lambda o: o["path"])
    return count, omitted, stopped_at


if __name__ == "__main__":
    main()
