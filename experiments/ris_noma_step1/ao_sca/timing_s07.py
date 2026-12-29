"""S07. Do rieng thoi gian tim kiem, mot tien trinh, 19 tinh huong kiem soat."""
from statistics import mean, median
from time import perf_counter

from compact12.testing.design import N_FIXED, SEEDS
from physics_update.v2.scenario import search_context
from .ao import solve_ao
from .evaluator import Evaluator
from .pso_baseline import run_pso
from .run_s02 import _jobs

METHODS = ("AO", "PSO5", "PSO60")


def schedule():
    # Dao thu tu de moi phuong phap duoc chay dau, giua va cuoi mot lan.
    for i, seed in enumerate(SEEDS):
        yield i + 1, seed, METHODS[i:] + METHODS[:i]


def _solve(ev, method, seed):
    # Tinh ca khoi tao S02 cua AO va khoi tao bay hat cua PSO.
    start = perf_counter()
    if method == "AO":
        result = solve_ao(ev)
        elapsed = perf_counter() - start
        return elapsed, result.outcome.score if result.found else None, result.evaluations
    run = run_pso(ev, seed, {"PSO5": "short", "PSO60": "full"}[method])
    elapsed = perf_counter() - start
    return elapsed, run["search_bob_rate"], run["budget"]


def benchmark(rt):
    # Khong doc tap kiem dinh. Sinh kenh, lap Evaluator va ghi tep ngoai dong ho.
    jobs, _ = _jobs(rt, controlled=True, sampled=False)
    rows = []
    count = 0
    for record, k, points in jobs:
        ctx = search_context(rt, record, k)
        for part, case in points:
            ev = Evaluator(rt, *ctx, case)
            if count == 0:
                # Khoi dong ca ba bo giai, bo lan nay khoi thong ke.
                for name in METHODS:
                    _solve(ev, name, SEEDS[0])
            for repeat, seed, names in schedule():
                for position, name in enumerate(names, 1):
                    seconds, rate, calls = _solve(ev, name, seed)
                    rows.append(dict(part=part, layout_id=record["layout_id"], k=k, **case,
                                     method=name, repeat=repeat, position=position,
                                     seed=None if name == "AO" else seed, seconds=seconds,
                                     rb_search=rate, evaluations=calls))
            count += 1
            print(f"Timing: {count}/{N_FIXED} controlled cases", flush=True)
    return rows


def timing_summary(rows):
    # Ba lan do AO chi de uoc luong thoi gian, khong tang so luot kiem dinh.
    stats = {}
    for name in METHODS:
        group = [r for r in rows if r["method"] == name]
        times = [r["seconds"] for r in group]
        ids = {(r["k"], r["case_index"], r["repeat"]) for r in group}
        if len(times) != N_FIXED * len(SEEDS) or len(ids) != len(times) or min(times) <= 0:
            raise ValueError("Incomplete timing benchmark")
        stats[name] = dict(runs=len(times), mean_seconds=mean(times), median_seconds=median(times))
    for data in stats.values():
        data["ratio_to_ao"] = data["mean_seconds"] / stats["AO"]["mean_seconds"]
    return stats
