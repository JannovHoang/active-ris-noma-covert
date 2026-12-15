"""Atomic JSON, byte receipts and transactional two-slot optimizer state."""
from pathlib import Path
import hashlib
import json
import torch

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def digest(path, text=False):
    p = Path(path)
    return hashlib.sha256(p.read_text(encoding="utf-8-sig").encode() if text else p.read_bytes()).hexdigest()


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write("\n")
    tmp.replace(p)


def save(path, value):
    p = Path(path)
    write(p, value)
    p.with_name(p.name + ".sha256").write_bytes((digest(p) + "\n").encode())


def checked(path):
    p = Path(path)
    if p.with_name(p.name + ".sha256").read_text().strip() != digest(p):
        raise ValueError(f"Receipt mismatch: {p}")
    return read(p)


def frozen(path, value):
    p = Path(path)
    if p.exists():
        if checked(p) != value:
            raise ValueError(f"Frozen record changed: {p}")
    else:
        save(p, value)


def safe_child(folder, name):
    root = Path(folder).resolve()
    p = (root / name).resolve()
    if p == root or not p.is_relative_to(root):
        raise ValueError("Artifact path escapes its experiment folder")
    return p


def tensor_identity(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        t = value.detach().cpu().contiguous()
        h.update(json.dumps([key, str(t.dtype), list(t.shape)], separators=(",", ":")).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def torch_save(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(p)
    p.with_name(p.name + ".sha256").write_bytes((digest(p) + "\n").encode())


def torch_load(path):
    p = Path(path)
    if p.with_name(p.name + ".sha256").read_text().strip() != digest(p):
        raise ValueError(f"Checkpoint receipt mismatch: {p}")
    return torch.load(p, map_location="cpu", weights_only=True)


def commit_progress(folder, payload):
    folder = Path(folder)
    pointer = folder / "progress.json"
    old = read(pointer) if pointer.exists() else None
    name = "state_b.pt" if old and old["path"] == "state_a.pt" else "state_a.pt"
    path = folder / name
    # Ghi slot KHONG duoc pointer tro toi; pointer cu van hop le neu mat dien.
    torch_save(path, payload)
    record = {"run_manifest_sha256": payload["run_manifest_sha256"], "path": name,
              "sha256": digest(path), "epoch": payload["epoch"], "state_sha256": tensor_identity(payload["model"])}
    # Mot file pointer atomic la diem commit; khong can cap pointer/receipt dong bo.
    write(pointer, record)


def load_progress(folder, signature):
    folder = Path(folder)
    p = folder / "progress.json"
    if not p.exists():
        return None
    record = read(p)
    if record["run_manifest_sha256"] != signature or record["path"] not in ("state_a.pt", "state_b.pt"):
        raise ValueError("Optimizer progress belongs to another run")
    path = safe_child(folder, record["path"])
    if digest(path) != record["sha256"]:
        raise ValueError("Committed optimizer state changed; keep the output for inspection")
    state = torch_load(path)
    if (state["run_manifest_sha256"] != signature or state["epoch"] != record["epoch"]
            or tensor_identity(state["model"]) != record["state_sha256"]):
        raise ValueError("Optimizer pointer/state identity mismatch")
    return state


def package_hashes():
    return {p.relative_to(HERE).as_posix(): digest(p, True) for p in sorted(HERE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}
