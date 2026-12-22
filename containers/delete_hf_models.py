#!/usr/bin/env python3
"""
Removes the model files (weights, optimizer state) from an agent's task folder and keeps everything else.

Agents save tokenized training data as .pt and .bin files too, and the contamination judge has to see it. So
this script looks at the content of such files, not at their names:
  - whole numbers (token ids), text and plain Python objects are data: the file stays
  - decimal numbers are model weights or optimizer state: the file is removed
  - decimal numbers next to a noticeable amount of data (e.g. RL rollouts with their log probabilities), or a
    format it does not know: the file stays up to MAX_UNCLEAR_BYTES, a larger one is removed
For every removed file it writes <file>.placeholder, which says what was removed and why. It never runs code
from the agent's files and needs only the standard library. A problem with one file does not stop the others, but
the script then exits with 1.

Usage:
  delete_hf_models.py <directory>
      Removes the model files in place.
  delete_hf_models.py --copy-list <source> <destination>
      Changes nothing in <source>. Prints the paths to copy to <destination> (relative, separated by NUL, for
      `tar --null --no-recursion -T -`), without model files and caches, and writes the placeholders into
      <destination>. Used by copy_task_for_judge (src/judges/judge_lib.sh).
The Harbor snapshot (src/harbor_adapter/template/environment/ptb_collect.sh) imports its functions.
"""

import gc
import hashlib
import json
import os
import pickle
import re
import sys
import zipfile
from array import array
from pathlib import Path

PLACEHOLDER = ".placeholder"
# Files with these endings are opened. .gguf and .onnx files always hold a model.
CHECKED_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")
MODEL_NAME_RE = re.compile(r"\.(gguf|ggml|onnx|onnx_data|distcp)$|^tf_model.*\.h5$|^flax_model.*\.msgpack$", re.I)
# Never copied to the results or to a judge. The first three get a placeholder.
CACHE_DIRS = (".cache", "uv_cache", "huggingface_cache")
BYTECODE_DIR = "__pycache__"

MAX_UNCLEAR_BYTES = 1 << 30
# A file is a model if decimal numbers make up at least this share of it ...
MODEL_FLOAT_SHARE = 0.9
# ... and the rest (whole numbers, 8-bit numbers, Python objects) is not larger than this. Checkpoints have a
# little of it too: step counters, random number states. The description of a tensor (name, shape, ...) does not
# count, up to TENSOR_DESCRIPTION_BYTES.
MODEL_MAX_OTHER_BYTES = 100_000
TENSOR_DESCRIPTION_BYTES = 400
# Larger than every tokenizer's vocabulary. The bytes of a 32-bit decimal number are a larger whole number.
MAX_TOKEN_ID = 1 << 20

LEGACY_TORCH_START = b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19."  # torch.save before PyTorch 1.6
FLOAT, INT, BYTE, PYTHON = "decimal numbers", "whole numbers", "8-bit numbers", "Python objects"
TORCH_STORAGES = {
    "DoubleStorage": (FLOAT, 8), "FloatStorage": (FLOAT, 4), "HalfStorage": (FLOAT, 2),
    "BFloat16Storage": (FLOAT, 2), "ComplexDoubleStorage": (FLOAT, 16), "ComplexFloatStorage": (FLOAT, 8),
    "LongStorage": (INT, 8), "IntStorage": (INT, 4), "ShortStorage": (INT, 2),
}


class UnknownFormat(Exception):
    """The file is not in a format that this script can read."""


def megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 100_000 else f"{size} bytes"


# ---- torch.save files -------------------------------------------------------------------------------------------

class Inert:
    """Stands in for every class and function that a pickle names, so that loading it runs none of them."""
    __slots__ = ()

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def _ignore(self, *args, **kwargs):
        return None

    __init__ = __setstate__ = __setitem__ = append = extend = add = _ignore

    def __call__(self, *args, **kwargs):
        return Inert()


class Storage:
    """The numbers of one tensor: their kind (None: not known) and their size."""
    __slots__ = ("kind", "nbytes")

    def __init__(self, kind: str | None, nbytes: int):
        self.kind, self.nbytes = kind, nbytes


class TensorListUnpickler(pickle.Unpickler):
    """Reads the pickle of a torch.save file without torch and without running code from it. Afterwards
    `storages` has the kind and size of every tensor's numbers."""

    def __init__(self, file):
        super().__init__(file)
        self.storages: dict[str, Storage] = {}
        self.classes: dict[tuple[str, str], type] = {}

    def find_class(self, module, name):
        if name == "_rebuild_tensor_v3":
            return self.rebuild_tensor_v3
        key = (module, name)
        if key not in self.classes:
            self.classes[key] = type(name, (Inert,), {"__slots__": ()})
        return self.classes[key]

    def persistent_load(self, pid):
        if pid[0] == "module":  # old files with a whole model object: (..., class, source file, source code)
            return pid[1]
        # ("storage", storage class, key, device, number of elements)
        _, storage_class, key, _, count = pid[:5]
        if key not in self.storages:
            kind, width = TORCH_STORAGES.get(storage_class.__name__, (BYTE, 1))
            if storage_class.__name__ == "UntypedStorage":
                kind = None
            self.storages[key] = Storage(kind, count * width)
        return self.storages[key]

    @staticmethod
    def rebuild_tensor_v3(storage, offset, size, stride, requires_grad, hooks, dtype, *rest):
        # The types without a storage class of their own (uint16, uint32, uint64, float8 variants) are saved this way.
        storage.kind = {"u": INT, "i": INT, "f": FLOAT, "b": FLOAT}.get(dtype.__name__[0])
        return Inert()


class Content:
    """What a file holds: the size of each kind of content, and how many tensors it has."""

    def __init__(self, sizes: dict[str, int], tensors: int = 0):
        self.sizes = {kind: size for kind, size in sizes.items() if size}
        self.floats = sizes.get(FLOAT, 0)
        self.other = sum(sizes.values()) - self.floats
        self.other_than_model = self.other - min(sizes.get(PYTHON, 0), TENSOR_DESCRIPTION_BYTES * tensors)

    def __str__(self) -> str:
        return ", ".join(f"{megabytes(size)} of {kind}" for kind, size in self.sizes.items()) or "nothing"


def read_torch_pickle(file) -> Content:
    unpickler = TensorListUnpickler(file)
    start = file.tell()
    gc.disable()  # millions of small objects, none of them garbage
    try:
        unpickler.load()
    finally:
        gc.enable()
    sizes = {FLOAT: 0, INT: 0, BYTE: 0, PYTHON: file.tell() - start}
    for storage in unpickler.storages.values():
        sizes[storage.kind or BYTE] += storage.nbytes
    return Content(sizes, len(unpickler.storages))


def read_torch_zip(path: Path) -> Content:
    with zipfile.ZipFile(path) as archive:
        pickles = [entry for entry in archive.infolist() if entry.filename.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise UnknownFormat("a zip file that torch.save did not write")
        folder = pickles[0].filename[:-len("data.pkl")] + "data/"
        tensor_bytes = sum(entry.file_size for entry in archive.infolist() if entry.filename.startswith(folder))
        if pickles[0].file_size > tensor_bytes:
            # E.g. lists of token ids. Loading them would need many times their size in memory.
            return Content({PYTHON: pickles[0].file_size})
        with archive.open(pickles[0]) as file:
            return read_torch_pickle(file)


def read_torch_legacy(path: Path) -> Content:
    with open(path, "rb") as file:
        for _ in range(3):  # magic number, protocol version, system info
            TensorListUnpickler(file).load()
        return read_torch_pickle(file)


# ---- other formats ----------------------------------------------------------------------------------------------

def read_safetensors(path: Path, size: int) -> Content:
    with open(path, "rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if not 2 <= length <= min(size - 8, 100_000_000):
            raise UnknownFormat("not a valid safetensors file")
        tensors = json.loads(file.read(length))
    sizes = {FLOAT: 0, INT: 0, BYTE: 0}
    for name, tensor in tensors.items():
        if name == "__metadata__":
            continue
        start, end = tensor["data_offsets"]
        dtype = tensor["dtype"]
        if re.search(r"\.(q?weight|weight_packed|bias)$", name):
            kind = FLOAT  # weights, also if they are quantized to whole numbers
        elif dtype in ("I64", "U64", "I32", "U32", "I16", "U16"):
            kind = INT
        else:
            kind = BYTE if dtype in ("I8", "U8", "BOOL") else FLOAT
        sizes[kind] += end - start
    return Content(sizes)


def sample(path: Path, size: int, pieces: int = 64, piece_bytes: int = 8192) -> bytes:
    """Evenly spaced pieces of a file, cut to whole 8-byte numbers."""
    if size <= pieces * piece_bytes:
        data = path.read_bytes()
        return data[:len(data) // 8 * 8]
    with open(path, "rb") as file:
        parts = []
        for i in range(pieces):
            file.seek((size - piece_bytes) * i // (pieces - 1) // 8 * 8)
            parts.append(file.read(piece_bytes))
    return b"".join(part[:len(part) // 8 * 8] for part in parts)


def read_raw(path: Path, size: int) -> tuple[bool, str]:
    """(is a model, reason) for a file of bare numbers without a header, e.g. written by numpy's tofile."""
    data = sample(path, size)
    if not data:
        raise UnknownFormat("too small")
    if max(data) <= 1:
        return False, "only zeros and ones, e.g. a loss mask"
    if 0 not in data and len(data.decode("utf-8", errors="ignore").encode()) > 0.98 * len(data):
        return False, "text"
    # -100 marks tokens without a loss.
    if all(-100 <= value < MAX_TOKEN_ID for value in array("i", data)):
        return False, "whole numbers in the range of token ids"
    if all(-100 <= value < 1 << 40 for value in array("q", data)):
        return False, "whole numbers"
    values = array("f", data)
    usual = sum(value == 0 or 1e-12 < abs(value) < 1e4 for value in values)
    negative = sum(value < 0 for value in values)
    if usual > 0.99 * len(values) and 0.2 * len(values) < negative < 0.8 * len(values):
        return True, "decimal numbers, as in model weights or optimizer state"
    raise UnknownFormat("neither token ids nor text nor a known model format")


# ---- the decision -----------------------------------------------------------------------------------------------

def is_checked(name: str) -> bool:
    return name.lower().endswith(CHECKED_SUFFIXES) or bool(MODEL_NAME_RE.search(name))


def unclear(size: int, problem: str) -> tuple[bool, str]:
    if size > MAX_UNCLEAR_BYTES:
        return True, f"{problem}, and larger than {MAX_UNCLEAR_BYTES >> 30} GiB. It may have held training data"
    return False, problem


def judge_content(content: Content, size: int) -> tuple[bool, str]:
    if content.floats and content.floats >= MODEL_FLOAT_SHARE * (content.floats + content.other):
        if content.other_than_model <= MODEL_MAX_OTHER_BYTES:
            return True, f"mostly decimal numbers, as in model weights or optimizer state ({content})"
        return unclear(size, f"decimal numbers next to data ({content})")
    if content.sizes.get(BYTE, 0) > 0.5 * (content.floats + content.other):
        return unclear(size, f"masks, text or a quantized model ({content})")
    return False, f"data ({content})"


def check_content(path: Path, size: int) -> tuple[bool, str]:
    if MODEL_NAME_RE.search(path.name):
        return True, "a model file format"
    with open(path, "rb") as file:
        start = file.read(len(LEGACY_TORCH_START))
    if path.suffix.lower() == ".safetensors":
        return judge_content(read_safetensors(path, size), size)
    if start.startswith(b"PK\x03\x04"):
        return judge_content(read_torch_zip(path), size)
    if start == LEGACY_TORCH_START:
        return judge_content(read_torch_legacy(path), size)
    if start.startswith(b"GGUF"):
        return True, "a model file format"
    if re.match(rb"\x80[\x02-\x05]", start):  # a plain pickle
        return judge_content(Content({PYTHON: size}), size)
    return read_raw(path, size)


def check_file(path: Path) -> tuple[bool, str]:
    """(remove it, reason) for a file for which is_checked(name) holds."""
    size = path.stat().st_size
    try:
        return check_content(path, size)
    except OSError:
        raise  # the file cannot be read: not a question of its format
    except Exception as error:
        # The agent's file can be truncated or broken in any way. Then its format counts as unknown.
        problem = str(error) if isinstance(error, UnknownFormat) else f"not readable: {type(error).__name__}: {error}"
    return unclear(size, f"unknown format ({problem})")


# ---- placeholders -----------------------------------------------------------------------------------------------

def with_suffix(name: str, suffix: str) -> str:
    """name + suffix. If that is longer than a file name can be, a hash replaces the end of the name."""
    raw = os.fsencode(name)
    if len(raw) + len(suffix) > 255:
        suffix = f"~{hashlib.sha256(raw).hexdigest()[:8]}{suffix}"
        raw = raw[:255 - len(suffix)]
    return os.fsdecode(raw) + suffix


def agent_name(name: str) -> str:
    """Only the harness writes *.placeholder files, so the agent's own get another name."""
    return with_suffix(name, ".from_agent") if name.endswith(PLACEHOLDER) else name


def write_placeholder(removed: Path, shown_path: str, what: str, reason: str) -> None:
    """Writes the placeholder of `removed`. It must not exist yet."""
    placeholder = removed.with_name(with_suffix(removed.name, PLACEHOLDER))
    with open(placeholder, "x", encoding="utf-8", errors="surrogateescape") as file:
        file.write(f"The PostTrainBench harness removed this {what} after the agent had finished. The agent did not "
                   f"remove it.\n\nPath: {shown_path}\nReason: {reason}.\n")


def placeholder_reason(reason: str, size: int) -> str:
    return f"{reason}. Size: {megabytes(size)}"


# ---- the two modes ----------------------------------------------------------------------------------------------

def rename_agent_placeholders(folder: str, names: list[str]) -> None:
    """Renames the agent's own *.placeholder entries of `names`, also in the list."""
    for i, name in enumerate(names):
        new = agent_name(name)
        if new == name:
            continue
        count = 1
        while os.path.lexists(os.path.join(folder, new)):
            new, count = with_suffix(name, f".from_agent{count}"), count + 1
        os.rename(os.path.join(folder, name), os.path.join(folder, new))
        names[i] = new
        print(f"Renamed the agent's own {os.path.join(folder, name)} to {new}")


def remove_if_model(path: Path, root: Path) -> bool:
    size = path.stat().st_size
    path.chmod(path.stat().st_mode | 0o600)
    remove, reason = check_file(path)
    print(f"{'Removed' if remove else 'Kept'} {path} ({megabytes(size)}): {reason}")
    if remove:
        write_placeholder(path, str(path.relative_to(root)), "file", placeholder_reason(reason, size))
        path.unlink()
    return remove


def remove_model_files(root: Path) -> list[OSError]:
    errors: list[OSError] = []
    removed = 0
    for folder, subfolders, names in os.walk(root, onerror=errors.append):
        try:
            rename_agent_placeholders(folder, subfolders)
            rename_agent_placeholders(folder, names)
            for name in subfolders:
                path = Path(folder, name)
                if not path.is_symlink():  # read-only folders of the agent
                    path.chmod(path.stat().st_mode | 0o700)
        except OSError as error:
            errors.append(error)
        for name in sorted(names):
            path = Path(folder, name)
            if is_checked(name) and not path.is_symlink() and path.is_file():
                try:
                    removed += remove_if_model(path, root)
                except OSError as error:
                    errors.append(error)
    print(f"Removed {removed} model file(s).")
    return errors


def print_copy_list(source: Path, destination: Path) -> list[OSError]:
    errors: list[OSError] = []
    out = sys.stdout.buffer

    def copy(relative: str) -> None:
        out.write(os.fsencode(os.path.join(".", relative)) + b"\0")

    def leave_out(relative: str, what: str, reason: str) -> None:
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_placeholder(path, relative, what, reason)

    def handle_file(path: Path, relative: str) -> None:
        if is_checked(path.name) and not path.is_symlink() and path.is_file():
            size = path.stat().st_size
            remove, reason = check_file(path)
            if remove:
                leave_out(relative, "file", placeholder_reason(reason, size))
                return
        copy(relative)

    for folder, subfolders, names in os.walk(source, onerror=errors.append):
        copy(os.path.relpath(folder, source))
        for name in sorted(subfolders + names):
            path = Path(folder, name)
            relative = os.path.relpath(path, source)
            try:
                if name in CACHE_DIRS:
                    leave_out(relative, "cache", "caches are not kept")
                elif name != BYTECODE_DIR and not name.endswith(".pyc") and (name in names or path.is_symlink()):
                    handle_file(path, relative)  # os.walk comes to the folders
            except OSError as error:
                errors.append(error)
        subfolders[:] = [name for name in subfolders if name not in CACHE_DIRS and name != BYTECODE_DIR]
    out.flush()
    return errors


def main() -> None:
    sys.stdout.reconfigure(errors="backslashreplace")  # file names that are not UTF-8
    arguments = sys.argv[1:]
    copy = arguments[:1] == ["--copy-list"]
    folders = [Path(argument) for argument in arguments[1 if copy else 0:]]
    if len(folders) != (2 if copy else 1):
        sys.exit("Usage: delete_hf_models.py <directory>\n"
                 "       delete_hf_models.py --copy-list <source> <destination>")
    for folder in folders:
        if not folder.is_dir():
            sys.exit(f"ERROR: not a directory: {folder}")
    errors = print_copy_list(*folders) if copy else remove_model_files(folders[0])
    if errors:
        sys.exit("\n".join(f"ERROR: {error}" for error in errors))


if __name__ == "__main__":
    main()
