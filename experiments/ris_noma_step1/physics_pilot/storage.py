"""Portable identities, atomic LF JSON and content-addressed receipts."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path, text=False):
    p = Path(path)
    data = p.read_text(encoding="utf-8-sig").encode() if text else p.read_bytes()
    return hashlib.sha256(data).hexdigest()


def package_hashes():
    # as_posix giu cung khoa manifest tren Windows va Linux.
    return {p.relative_to(HERE).as_posix(): file_hash(p, text=True)
            for p in sorted(HERE.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + ".tmp")
    # Chi dinh LF de JSON sinh tren Windows van qua git diff --check mac dinh.
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(p)


def save(path, value):
    p = Path(path)
    write(p, value)
    p.with_suffix(p.suffix + ".sha256").write_bytes((file_hash(p) + "\n").encode("ascii"))


def cached(path, signature):
    p = Path(path)
    receipt = p.with_suffix(p.suffix + ".sha256")
    if not p.exists():
        if receipt.exists():
            raise ValueError(f"Orphan receipt: {receipt}")
        return None
    if not receipt.is_file() or receipt.read_text().strip() != file_hash(p):
        raise ValueError(f"Missing/mismatched receipt: {p}; keep the output and investigate")
    value = read(p)
    if value.get("manifest_sha256") != signature:
        raise ValueError(f"Cache belongs to another manifest: {p}")
    return value
