"""Portable content identities and LF files with explicit receipts."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def identity(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def file_hash(path, text=False):
    p = Path(path)
    return hashlib.sha256(p.read_text(encoding="utf-8-sig").encode() if text else p.read_bytes()).hexdigest()


def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_name(p.name + ".tmp")
    # Ghi LF ro rang de Windows va Git khong doi checksum cua ket qua.
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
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
        raise ValueError(f"Missing or damaged receipt: {p}; keep files for inspection")
    value = read(p)
    if value.get("manifest_sha256") != signature:
        raise ValueError(f"Cache belongs to another experiment: {p}")
    return value


def immutable(path, value, signature):
    previous = cached(path, signature)
    if previous is not None:
        if previous != value:
            raise ValueError(f"Frozen artifact changed: {path}")
    else:
        save(path, value)


def table(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def package_hashes():
    return {p.relative_to(HERE).as_posix(): file_hash(p, True) for p in sorted(HERE.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}
