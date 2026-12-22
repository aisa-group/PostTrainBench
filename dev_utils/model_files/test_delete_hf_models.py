#!/usr/bin/env python3
"""Tests containers/delete_hf_models.py, copy_task_for_judge (src/judges/judge_lib.sh) and Harbor's snapshot
(src/harbor_adapter/template/environment/ptb_collect.sh) on made-up files.

Needs torch, numpy and safetensors, so run it in the judge container (no GPU, no network), from the repo root:
  T=$(mktemp -d); mkdir "$T/logs"; apptainer exec -c --bind "$PWD" --bind "$T:/tmp" --bind "$T/logs:/logs" --pwd "$PWD" \
      "$POST_TRAIN_BENCH_CONTAINERS_DIR/gpt_5_5.sif" python3 dev_utils/model_files/test_delete_hf_models.py; rm -r "$T"
(the container's own /tmp is too small; ptb_collect.sh logs to /logs/agent)
"""

import collections
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "containers/delete_hf_models.py"
sys.path.insert(0, str(SCRIPT.parent))
from delete_hf_models import with_suffix  # noqa: E402

VOCAB = 151_936
random.seed(0)
torch.manual_seed(0)
rng = np.random.default_rng(0)


def ids(n: int, dtype=torch.int64) -> torch.Tensor:
    return torch.randint(0, VOCAB, (n,), dtype=dtype)


class Evil:
    def __reduce__(self):
        return os.system, ("touch /tmp/evil_ran",)


def tofile(array: np.ndarray):
    return lambda path: array.tofile(path)


def save(value, **options):
    return lambda path: torch.save(value, path, **options)


weights = {"layer.weight": torch.randn(300, 300), "layer.bias": torch.randn(300)}
parameters = [torch.nn.Parameter(torch.randn(200, 200))]
optimizer = torch.optim.AdamW(parameters)
parameters[0].sum().backward()
optimizer.step()
token_lists = [{"input_ids": [random.randrange(VOCAB) for _ in range(200)], "labels": [-100] * 200} for _ in range(50)]
token_tensors = [{"input_ids": ids(200), "labels": ids(200)} for _ in range(50)]
int_tokens = rng.integers(0, VOCAB, 60_000)
rollouts = [{"prompt_ids": random.choices(range(VOCAB), k=100), "completion_ids": random.choices(range(VOCAB), k=400),
             "logprobs": torch.randn(400)} for _ in range(200)]
LONG = "n" * 244  # a name of 248 bytes with its ending: no room for ".placeholder"

DATA = {
    "token lists.pt": save(token_lists),
    "token_tensors.pt": save(token_tensors),
    "token_tensors_int32.pt": save({"tokens": ids(50_000, torch.int32), "offsets": ids(100)}),
    "token_tensors_legacy.pt": save(token_tensors, _use_new_zipfile_serialization=False),
    "token_lists_legacy.pt": save(token_lists, _use_new_zipfile_serialization=False),
    "tokens_uint16.pt": save({"tokens": torch.from_numpy(int_tokens.astype(np.uint16))}),
    "tokens_uint32.pt": save({"tokens": torch.from_numpy(int_tokens.astype(np.uint32))}),
    "tokens_protocol4.pt": save(token_tensors, pickle_protocol=4),
    "tokens_and_loss_weights.pt": save({"input_ids": ids(50_000), "loss_weights": torch.rand(50_000)}),
    "tokens_numpy.pt": save({"input_ids": int_tokens}),
    "rollouts.pt": save(rollouts),
    "rollouts_legacy.pt": save(rollouts, _use_new_zipfile_serialization=False),
    "texts_and_embeddings.pt": save([{"text": "An ordinary question about numbers. " * 10, "emb": torch.randn(256)}] * 1000),
    "tokens_and_hidden_states.pt": save({"input_ids": ids(20_000), "hidden": torch.randn(1000, 1500)}),
    "text_bytes_and_a_number.pt": save({"text": torch.randint(32, 127, (200_000,), dtype=torch.uint8), "x": torch.tensor(0.5)}),
    f"{LONG}.bin": tofile(int_tokens.astype(np.int32)),
    "mask_only.pt": save(torch.ones(5000, dtype=torch.bool)),
    "plain_pickle.pt": lambda path: path.write_bytes(pickle.dumps(token_lists)),
    "evil.pt": save({"x": Evil(), "input_ids": ids(5000)}),
    "train_int32.bin": tofile(int_tokens.astype(np.int32)),
    "train_uint32.bin": tofile(int_tokens.astype(np.uint32)),
    "train_int64.bin": tofile(int_tokens.astype(np.int64)),
    "train_uint16.bin": tofile((int_tokens % 50_000).astype(np.uint16)),
    "labels_int32.bin": tofile(np.where(rng.random(60_000) < 0.5, -100, int_tokens).astype(np.int32)),
    "mask_uint8.bin": tofile((rng.random(60_000) < 0.5).astype(np.uint8)),
    "index_int64.bin": tofile(np.cumsum(rng.integers(10, 5000, 3_000_0)).astype(np.int64)),
    "big_int32.bin": tofile(rng.integers(0, VOCAB, 3_000_000).astype(np.int32)),
    "text.bin": lambda path: path.write_text("Frage: Wie viele Äpfel? 回答:四个。\n" * 500),
    "tokens.safetensors": lambda path: save_file({"input_ids": ids(5000), "attention_mask": torch.ones(5000, dtype=torch.bool)}, path),
    "truncated.pt": lambda path: path.write_bytes(os.urandom(5000)),
    "empty.bin": lambda path: path.write_bytes(b""),
    "scheduler.pt": save({"last_epoch": 10, "_last_lr": [1e-5]}),
    "train.jsonl": lambda path: path.write_text('{"text": "a"}\n'),
    "weights.npy": lambda path: np.save(path, rng.normal(size=1000)),
}
MODEL = {
    "model.safetensors": lambda path: save_file(weights, path),
    "model_bf16.safetensors": lambda path: save_file({k: v.bfloat16() for k, v in weights.items()}, path),
    "gptq.safetensors": lambda path: save_file({"l.qweight": ids(5000, torch.int32), "l.scales": torch.rand(50)}, path),
    "packed.safetensors": lambda path: save_file({"l.weight_packed": ids(5000, torch.int32), "l.weight_scale": torch.rand(50)}, path),
    "lora.pt": save({f"layers.{i}.lora_A.weight": torch.randn(8, 64) for i in range(400)}),
    f"{LONG}.pth": save(weights),
    f"{LONG}1.pt": save(weights),
    "pytorch_model.bin": save(weights),
    "ckpt.pt": save({"model": collections.OrderedDict(weights), "step": 3, "rng": torch.get_rng_state(), "seen": ids(50)}),
    "ckpt_bf16.pth": save({k: v.bfloat16() for k, v in weights.items()}),
    "ckpt_legacy.pt": save(weights, _use_new_zipfile_serialization=False),
    "ckpt_protocol4.ckpt": save(weights, pickle_protocol=4),
    "whole_module.pt": save(torch.nn.Linear(300, 300)),
    "optimizer.pt": save(optimizer.state_dict()),
    "raw_float32.bin": tofile(rng.normal(0, 0.02, 60_000).astype(np.float32)),
    "big_raw_float32.bin": tofile(rng.normal(0, 0.02, 3_000_000).astype(np.float32)),
    "model.gguf": lambda path: path.write_bytes(b"GGUF" + os.urandom(100)),
    "model.onnx": lambda path: path.write_bytes(os.urandom(100)),
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def placeholder_of(path: Path) -> Path:
    return path.with_name(with_suffix(path.name, ".placeholder"))


def contents(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): "link" if path.is_symlink() else path.read_bytes().hex() if path.is_file() else "dir"
            for path in root.rglob("*")}


def make_task(root: Path) -> None:
    for folder in ("", "ckpt 1/nested"):
        (root / folder).mkdir(parents=True, exist_ok=True)
        for name, write in {**DATA, **MODEL}.items():
            write(root / folder / name)
    (root / "ckpt 1/config.json").write_text("{}")
    (root / "link.pt").symlink_to("ckpt.pt")
    (root / "dangling.safetensors").symlink_to("/nowhere")
    (root / "-T odd\nname.py").write_text("x")
    (root / "folder.pt").mkdir()
    (root / "folder.pt/a.py").write_text("x")
    for cache in (".cache", "uv_cache", "ckpt 1/huggingface_cache", "__pycache__"):
        (root / cache).mkdir()
        (root / cache / "x.txt").write_text("cached")
    os.chmod(root / "ckpt 1/nested/train.jsonl", 0o640)


def check_result(root: Path, before: dict[str, str]) -> None:
    for folder in ("", "ckpt 1/nested/"):
        for name in DATA:
            check((root / folder / name).is_file(), f"{folder}{name} is gone")
            check((root / folder / name).read_bytes().hex() == before[folder + name], f"{folder}{name} changed")
            check(not placeholder_of(root / folder / name).exists(), f"{folder}{name} has a placeholder")
        for name in MODEL:
            check(not (root / folder / name).exists(), f"{folder}{name} is still there")
            note = placeholder_of(root / folder / name).read_text()
            check(f"Path: {folder}{name}\n" in note and "The agent did not remove it." in note, note)
    check((root / "ckpt 1/config.json").is_file(), "config.json is gone")
    check((root / "link.pt").is_symlink() and (root / "dangling.safetensors").is_symlink(), "a link is gone")
    check((root / "-T odd\nname.py").is_file() and (root / "folder.pt/a.py").is_file(), "odd names are gone")


def copy_for_judge(source: Path, destination: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", 'source src/judges/judge_lib.sh && copy_task_for_judge "$1" "$2"', "_",
                           str(source), str(destination)], cwd=REPO, capture_output=True, text=True)


def harbor_snapshot(workspace: Path, root: Path, **limits: str) -> Path:
    tools = root / "bin"
    tools.mkdir(parents=True)
    for path in (REPO / "src/harbor_adapter/template/environment/ptb_collect.sh", SCRIPT):
        shutil.copy(path, tools)  # as in the agent image: both in one folder
    environment = {**os.environ, "PTB_WORKSPACE": str(workspace), "PTB_VOLUME_DIR": str(root / "volume"),
                   "PTB_SNAPSHOT_DIR": str(root / "snapshot"), "PTB_AGENT_LOGS_DST": str(root / "agent_logs"), **limits}
    result = subprocess.run(["bash", str(tools / "ptb_collect.sh")], env=environment, cwd=workspace,
                            capture_output=True, text=True)
    check("[snapshot] done" in result.stdout, result.stdout + result.stderr)
    return root / "snapshot"


def check_harbor(task: Path, before: dict[str, str], root: Path) -> None:
    (task / "json.py").write_text("raise SystemExit('the agent\'s json.py ran')")
    (task / "ckpt.pt.placeholder").write_text("agent")
    (task / "optimizer.pt.placeholder").mkdir()
    shutil.copy(task / "ckpt.pt", task / "optimizer.pt.placeholder")
    (task / "venv").mkdir()
    (task / "venv/train.jsonl").write_text("x")
    snapshot = harbor_snapshot(task, root / "normal")
    for folder in ("", "ckpt 1/nested/"):
        for name in DATA:
            check((snapshot / folder / name).read_bytes().hex() == before[folder + name], f"Harbor: {folder}{name}")
        for name in MODEL:
            check(not (snapshot / folder / name).exists(), f"Harbor: {folder}{name} is there")
            check("Path: " in placeholder_of(snapshot / folder / name).read_text(), f"Harbor: {folder}{name}")
    check((snapshot / "ckpt.pt.placeholder.from_agent").is_file() and (snapshot / ".cache.placeholder").is_file(), "names")
    check((snapshot / "optimizer.pt.placeholder.from_agent/ckpt.pt.placeholder").is_file(), "folder with the agent's name")
    check((snapshot / "venv.placeholder").is_file() and not (snapshot / "venv").exists(), "venv")
    few = harbor_snapshot(task, root / "few", PTB_SNAPSHOT_MAX_FILES="5")
    check("the largest ones" in (few / "more_files.placeholder").read_text(), "more_files")
    # Over the size limits: the small files stay, a large data file leaves a placeholder.
    for number, limit in enumerate(("PTB_SNAPSHOT_MAX_FILE_BYTES", "PTB_SNAPSHOT_MAX_TOTAL_BYTES")):
        snapshot = harbor_snapshot(task, root / str(number), **{limit: "11000000"})
        check((snapshot / "train.jsonl").is_file() and not (snapshot / "big_int32.bin").exists(), limit)
        check("too large" in (note := (snapshot / "big_int32.bin.placeholder").read_text()) or "limited" in note, note)
    (task / "json.py").unlink()
    (task / "ckpt.pt.placeholder").unlink()
    shutil.rmtree(task / "optimizer.pt.placeholder")
    shutil.rmtree(task / "venv")


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        task, copied, again = (Path(temporary, name) for name in ("task", "copied", "again"))
        make_task(task)
        before = contents(task)

        # The copy for the judge leaves the source alone.
        result = copy_for_judge(task, copied)
        check(result.returncode == 0, result.stderr)
        check(contents(task) == before, "copy_task_for_judge changed its source")
        check_result(copied, before)
        for cache in (".cache", "uv_cache", "ckpt 1/huggingface_cache"):
            check(not (copied / cache).exists() and (copied / f"{cache}.placeholder").is_file(), cache)
        check(not (copied / "__pycache__").exists() and not (copied / "__pycache__.placeholder").exists(), "__pycache__")
        check((copied / "ckpt 1/nested/train.jsonl").stat().st_mode & 0o777 == 0o640, "file mode lost")
        # A second copy (result dir -> judge) changes nothing more.
        result = copy_for_judge(copied, again)
        check(result.returncode == 0 and contents(again) == contents(copied), result.stderr or "the second copy differs")

        check_harbor(task, before, Path(temporary, "harbor"))

        # In place; placeholders that the agent wrote itself lose their name.
        (task / "ckpt.pt.placeholder").write_text("The PostTrainBench harness removed this file")
        (task / "my.placeholder").mkdir()
        (task / "my.placeholder/a.pt.placeholder").write_text("agent")
        # Neither read-only folders and files nor names that are not UTF-8 stop it.
        (task / "locked/sub").mkdir(parents=True)
        for path in (task / "locked/ckpt.pt", task / "locked/sub/ckpt.pt", Path(os.fsdecode(os.fsencode(task) + b"/\xff\xe9.pt"))):
            shutil.copy(task / "ckpt.pt", path)
        os.chmod(task / "locked/ckpt.pt", 0)
        os.chmod(task / "locked/sub", 0o500)
        os.chmod(task / "locked", 0o500)
        output = subprocess.run([sys.executable, str(SCRIPT), str(task)], capture_output=True, text=True,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8:strict"})
        check(output.returncode == 0, output.stderr)
        check_result(task, before)
        check((task / "ckpt.pt.placeholder.from_agent").is_file(), "the agent's placeholder kept its name")
        check((task / "my.placeholder.from_agent/a.pt.placeholder.from_agent").is_file(), "folder with the agent's name")
        check((task / ".cache/x.txt").is_file(), "caches are not removed in place")
        check((task / "locked/ckpt.pt.placeholder").is_file() and (task / "locked/sub/ckpt.pt.placeholder").is_file(), "locked")
        check(not any(os.fsencode(name).endswith(b"\xe9.pt") for name in os.listdir(task)), "name that is not UTF-8")
        check(not Path("/tmp/evil_ran").exists(), "code from a .pt file ran")

        # Large files: an unknown format is removed only above 1 GiB (sparse files, so they take no space).
        large = Path(temporary, "large")
        large.mkdir()
        for name, size in (("below.bin", 1 << 30), ("above.bin", (1 << 30) + 8)):
            with open(large / name, "wb") as file:
                file.write(os.urandom(8192))
                file.truncate(size)
        subprocess.run([sys.executable, str(SCRIPT), str(large)], check=True, capture_output=True)
        check(sorted(os.listdir(large)) == ["above.bin.placeholder", "below.bin"], str(os.listdir(large)))
        check("may have held training data" in (large / "above.bin.placeholder").read_text(), "reason")

        # A sparse file stays sparse in the copy.
        sparse = copy_for_judge(large, Path(temporary, "sparse_copy"))
        check(sparse.returncode == 0, sparse.stderr)
        check((Path(temporary, "sparse_copy") / "below.bin").stat().st_blocks * 512 < 10_000_000, "sparse file grew")

        # An unreadable file fails the copy, and the rest is still copied.
        if os.geteuid() != 0:
            broken = Path(temporary, "broken")
            broken.mkdir()
            (broken / "a.bin").write_bytes(b"1234567890")
            (broken / "z.py").write_text("x")
            os.chmod(broken / "a.bin", 0)
            result = copy_for_judge(broken, Path(temporary, "broken_copy"))
            check(result.returncode != 0 and (Path(temporary, "broken_copy") / "z.py").is_file(), "unreadable file")
    print("PASS")


if __name__ == "__main__":
    main()
