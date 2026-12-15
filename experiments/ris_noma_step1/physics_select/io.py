"""LF receipts, frozen records and protected input identities."""
from pathlib import Path
from physics_data.storage import read, save, cached, immutable, identity, table, file_hash

HERE = Path(__file__).resolve().parent


def package_hashes():
    return {p.relative_to(HERE).as_posix(): file_hash(p, True) for p in sorted(HERE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def checked(path):
    p = Path(path)
    if p.with_name(p.name + ".sha256").read_text().strip() != file_hash(p):
        raise ValueError(f"Missing or changed receipt: {p}")
    return read(p)


def load(path, signature):
    value = cached(path, signature)
    if value is None:
        raise ValueError(f"Required frozen artifact missing: {path}")
    return value


def protected_inventory(repo):
    root = Path(repo)
    folders = [root / n for n in ("experiments", "tools", "models", "datasets/physics_data")]
    folders += [p for p in (root / "results").iterdir()
                if p.is_dir() and p.name not in ("physics_select", "step7h_test40")]
    return {p.relative_to(root).as_posix(): file_hash(p) for folder in folders if folder.exists()
            for p in sorted(folder.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts}


def scientific_files(output):
    mutable = {"invocation.json", "invocation.json.sha256", "verification.json", "verification.json.sha256",
               "replay.json", "replay.json.sha256", "failure.json", "inventory.json", "inventory.json.sha256"}
    root = Path(output)
    return {p.relative_to(root).as_posix(): file_hash(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.relative_to(root).as_posix() not in mutable}


def verify_inventory(output, signature):
    value = load(Path(output) / "inventory.json", signature)
    if value["files"] != scientific_files(output):
        raise ValueError("Completed selection inventory changed")
