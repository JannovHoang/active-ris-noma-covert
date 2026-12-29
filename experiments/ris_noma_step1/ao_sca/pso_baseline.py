"""S06. PSO 5 va 60 vong voi cung can Chuong 3 va bo danh gia cua S05."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compact12.testing.design import SEEDS
from physics_update.v2.scenario import P, fading, layout_for, open_runtime, search_context
from physics_update.v2.search import solve
from .evaluator import Evaluator

ROOT = Path(__file__).resolve().parents[3]
SWEEPS = {"short": 5, "full": 60}
SWARM = P["pso"]["swarm_size"]
_RUNTIME = None

# Dung dung ngan sach, seed va so luong mau cua thi nghiem da chot.
if (SWARM != 30 or P["pso"]["sweeps"] != SWEEPS["full"] or 150 not in P["short_budgets"]
        or SEEDS != P["evaluation_seeds"] or SEEDS != [101, 202, 303]
        or P["samples"]["search"] != 10000 or P["samples"]["test"] != 100000):
    raise ValueError("Unexpected PSO or sampling protocol")


def run_pso(ev, seed, method):
    """Chay PSO ngau nhien, khong chen nghiem mang, S02 hoac S05 vao bay hat."""
    if not isinstance(ev, Evaluator) or ev.bank.role != "search":
        raise ValueError("PSO needs an S01 search evaluator")
    if method not in SWEEPS or seed not in SEEDS:
        raise ValueError("Unknown PSO method or seed")
    sweeps = SWEEPS[method]
    budget = SWARM * sweeps

    # Hai lich quan tinh khac nhau. Khong cat 5 vong dau cua lan chay 60 vong.
    start = perf_counter()
    result = solve(ev, seed, budget, initial=None)
    elapsed = perf_counter() - start
    steps = result["history"]
    if (len(steps) != sweeps or result["budget"] != budget or result["seed"] != seed
            or result["search_entropy"] != ev.bank.key or result["order"] != ev.order.tolist()
            or result["search_target"] != ev.dep_target):
        raise ArithmeticError("PSO protocol mismatch")

    # Vong dau chi danh gia. Cac vong tiep theo giam w theo lich cua tung phuong phap.
    for i, step in enumerate(steps, 1):
        if step["evaluations"] != SWARM * i or step["sweep"] != i:
            raise ArithmeticError("Wrong evaluation count")
    last = steps[-1]
    if (steps[0]["inertia_used_for_update"] is not None
            or not np.isclose(steps[1]["inertia_used_for_update"], P["pso"]["inertia_start"])
            or not np.isclose(last["inertia_used_for_update"], P["pso"]["inertia_end"])
            or last["gbest_feasible"] != result["search_feasible"]
            or last["gbest_score"] != result["search_bob_rate"]):
        raise ArithmeticError("Invalid PSO trace")

    # Kiem dinh ca nghiem it vi pham nhat neu chua co nghiem kha thi tren mau tim kiem.
    return dict(result, method=method, sweeps=sweeps, seconds_total=elapsed,
                violation=last["gbest_violation"])


def search_group(rt, job):
    record, k, points = job
    context = search_context(rt, record, k)
    rows = []
    for part, case in points:
        # Ca sau lan chay dung chung kenh, thu tu SIC va can phu thuoc tung tinh huong.
        ev = Evaluator(rt, *context, case)
        runs = []
        for seed in SEEDS:
            short = run_pso(ev, seed, "short")
            full = run_pso(ev, seed, "full")
            for key in ("initial_entropy", "update_entropy", "search_entropy", "order"):
                if short[key] != full[key]:
                    raise ArithmeticError(f"Unpaired iterations: {key}")
            if short["history"][0] != full["history"][0]:
                raise ArithmeticError("Different initial populations or scores")
            runs.extend((short, full))
        rows.append(dict(part=part, layout_id=record["layout_id"], k=k, case=case,
                         order=ev.order.tolist(), bounds=ev.domain.array().tolist(),
                         search_key=list(ev.bank.key), runs=runs))
    return rows


def audit_group(rt, rows):
    """Chi doc nghiem da chot. Khong chon seed hoac dieu chinh lai theo ket qua test."""
    first = rows[0]
    c, layout = layout_for(rt, first["layout_id"], first["k"])
    bank = fading(rt, c, layout, "test")
    scores = []
    for row in rows:
        if (bank.key[1:3] != (row["layout_id"], row["k"])
                or tuple(row["search_key"]) == bank.key):
            raise ValueError("Inconsistent independent audit bank")
        ev = Evaluator(rt, c, layout, bank, np.asarray(row["order"]), row["case"])
        if ev.domain.array().tolist() != row["bounds"]:
            raise ValueError("Search and audit bounds differ")
        group = []
        for run in row["runs"]:
            # S01 quet DEP thuc nghiem tren 100.000 cap cong suat voi xi goc.
            start = perf_counter()
            score = ev.assess(run["allocation"])
            elapsed = perf_counter() - start
            if score["allocation"] != run["allocation"] or score["order"] != run["order"]:
                raise ArithmeticError("Allocation or SIC order changed during audit")
            group.append(dict(score, method=run["method"], seed=run["seed"], seconds_audit=elapsed))
        scores.append(group)
    return scores


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(data):
    return sha256(encoded(data)).hexdigest()


def _save(path, key, rows):
    # Ghi tep tam cung thu muc. Neu bi ngat, lan sau chi phai chay lai nhom dang do.
    content = encoded(dict(key=key, rows=rows))
    digest = sha256(content).hexdigest()
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(digest.encode("ascii") + b"\n" + content, compresslevel=1))
    temp.replace(path)
    return digest


def load_group(path, key):
    """Kiem tra tep luu truoc khi dung lai hoac ghep vao bao cao."""
    if path.resolve() != path:
        raise ValueError("Unexpected checkpoint path")
    digest, data = gzip.decompress(path.read_bytes()).split(b"\n", 1)
    if sha256(data).hexdigest().encode("ascii") != digest:
        raise ValueError(f"Changed checkpoint: {path.name}")
    content = json.loads(data)
    if content["key"] != key:
        raise ValueError(f"Different job or settings: {path.name}")
    return content["rows"], digest.decode("ascii")


def init_worker():
    # Moi tien trinh tu nap ma vat ly mot lan, phu hop ca Windows.
    global _RUNTIME
    _RUNTIME = open_runtime(ROOT)
    _RUNTIME.module("pso")


def run_group(task):
    """Chi truyen thong so nho giua cac tien trinh. Mau kenh duoc sinh tai cho."""
    job, search_path, key, audit_path = task
    if audit_path is None:
        if search_path.is_file():
            load_group(search_path, key)
            return True
        _save(search_path, key, search_group(_RUNTIME, job))
    else:
        # Gan ket qua kiem dinh voi dung tep nghiem da sinh trong pha tim kiem.
        rows, digest = load_group(search_path, key)
        if audit_path.is_file():
            load_group(audit_path, digest)
            return True
        _save(audit_path, digest, audit_group(_RUNTIME, rows))
    return False
