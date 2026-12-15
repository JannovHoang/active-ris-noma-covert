"""Authenticated inputs, immutable result files and byte-preserving inventory."""
from pathlib import Path
from physics_data.storage import read, write, save, cached, immutable, identity, file_hash, table
from physics_select.io import checked

HERE = Path(__file__).resolve().parent
MUTABLE = {"inventory.json", "inventory.json.sha256", "invocation.json", "invocation.json.sha256",
           "verification.json", "verification.json.sha256", "replay.json", "replay.json.sha256", "failure.json"}


def package_hashes():
    return {p.relative_to(HERE).as_posix(): file_hash(p, True) for p in sorted(HERE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def load(path, signature):
    value = cached(path, signature)
    if value is None:
        raise ValueError(f"Required frozen artifact missing: {path}")
    return value


def scientific_files(output):
    root = Path(output)
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() not in MUTABLE}


def verify_inventory(output, signature):
    value = load(Path(output) / "inventory.json", signature)
    if value["files"] != scientific_files(output):
        raise ValueError("Completed benchmark inventory changed")


def protected_inventory(repo):
    root = Path(repo)
    folders = [root / n for n in ("experiments", "tools", "models", "datasets/physics_data")]
    # Benchmark cu duoc giu nguyen; khong mo archive final test cu de chon cau hinh.
    folders += [p for p in (root / "results").iterdir()
                if p.is_dir() and p.name not in ("physics_benchmark", "step7h_test40")]
    return {p.relative_to(root).as_posix(): file_hash(p) for folder in folders if folder.exists()
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts}
