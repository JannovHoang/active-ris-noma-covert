"""S02. Kiem tra diem khoi tao cho AO-SCA, chua toi uu toc do Bob."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import unittest

# Tai cac module tu thu muc du an, khong can cai goi rieng.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.bounds import CONFIG
from ao_sca.evaluator import Evaluator
from ao_sca.initializer import MAX_HALVINGS, S_FRACTIONS, initialize
from compact12.testing.design import COUNTS, FIRST, NUMBER, grid
from physics_update.runtime import digest
from physics_update.v2.scenario import (P, accepted_layouts, cases, fading, layout_for,
                                         open_runtime, search_context)


def _jobs(rt, controlled, sampled):
    # Dung dung cac bo tri, cap tham so va ma ca cua T13.
    log = []
    selected = accepted_layouts(rt, FIRST, FIRST + 1000, COUNTS,
                                NUMBER if sampled else 1, log.append)
    points = grid()
    jobs = []
    for pos, record in enumerate(selected):
        for k in COUNTS:
            batch = []
            if controlled and pos == 0:
                batch.extend(("controlled", p) for p in points[k])
            if sampled:
                batch.extend(("sampled", p) for p in cases(record["layout_id"]))
            jobs.append((record, k, batch))
    return jobs, dict(screened=len(log), accepted=[r["layout_id"] for r in selected])


def _search(job, rt):
    record, k, points = job
    # Cung bo tri va K dung chung tap mau tim kiem va thu tu SIC.
    ctx = search_context(rt, record, k)
    rows = []
    for part, case in points:
        ev = Evaluator(rt, *ctx, case)
        start = perf_counter()
        result = initialize(ev)
        elapsed = perf_counter() - start
        row = dict(part=part, layout_id=record["layout_id"], k=k, case=case,
                   order=ev.order.tolist(), search_key=ev.bank.key, bounds=ev.domain.array().tolist(),
                   found=result.found, allocation=result.allocation, attempts=result.attempts,
                   evaluations=result.evaluations, rate_calls=result.rate_calls, seconds_init=elapsed)
        if result.found:
            row.update(rb_search=result.outcome.score, search=result.outcome.metrics)
        else:
            row["status"] = "no_start_found"
        rows.append(row)
    return rows


def _audit(rows, rt):
    # Chi doc nghiem da chot. Khong goi lai initialize sau kiem dinh.
    first = rows[0]
    c, layout = layout_for(rt, first["layout_id"], first["k"])
    bank = fading(rt, c, layout, "test")
    for row in rows:
        if not row["found"]:
            continue
        if bank.key == row["search_key"] or (row["layout_id"], row["k"]) != bank.key[1:3]:
            raise ValueError("Inconsistent test bank")
        # Dung lai thu tu tu tap tim kiem, ke ca khi kenh kiem dinh thay doi.
        ev = Evaluator(rt, c, layout, bank, np.asarray(row["order"]), row["case"])
        if ev.domain.array().tolist() != row["bounds"]:
            raise ValueError("Inconsistent search and audit domains")
        row["audit"] = ev.assess(row["allocation"])
    return rows


def _batch(pool, function, jobs, rt, name):
    output = []
    for i, group in enumerate(pool.map(partial(function, rt=rt), jobs), 1):
        output.append(group)
        if i == len(jobs) or i % 20 == 0:
            print(f"{name}: {i}/{len(jobs)} groups", flush=True)
    return output


def _counts(rows, audit):
    # Luon giu mau so gom ca cac ca khong tim duoc diem xuat phat.
    found = sum(r["found"] for r in rows)
    info = dict(cases=len(rows), found=found, no_start=len(rows) - found,
                evaluations=sum(r["evaluations"] for r in rows),
                rate_calls=sum(r["rate_calls"] for r in rows))
    if audit:
        checked = [r["audit"] for r in rows if r["found"]]
        info.update(audited=len(checked), passed=sum(a["passed"] for a in checked))
    return info


def run_cases(rt, args):
    jobs, layouts = _jobs(rt, args.controlled, args.sampled)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        groups = _batch(pool, _search, jobs, rt, "Search")
        # Chi sinh mau kiem dinh sau khi tat ca ca tim kiem da ket thuc.
        if args.audit:
            groups = _batch(pool, _audit, groups, rt, "Independent audit")
    rows = [r for group in groups for r in group]
    summary = {}
    for part, expected in (("controlled", 19), ("sampled", 1600)):
        if not getattr(args, part):
            continue
        subset = [r for r in rows if r["part"] == part]
        keys = {(r["layout_id"], r["k"], r["case"]["case_index"]) for r in subset}
        if len(subset) != expected or len(keys) != expected:
            raise ValueError(f"Missing or duplicate {part} cases")
        total = _counts(subset, args.audit)
        total["by_k"] = {str(k): _counts([r for r in subset if r["k"] == k], args.audit)
                         for k in COUNTS}
        summary[part] = total
        print(f"{part}: starts {total['found']}/{expected}", end="")
        if args.audit:
            print(f", passed {total['passed']}/{expected} ({total['audited']} audited)", end="")
        print()
    return dict(layouts=layouts, summary=summary, cases=rows)


def main():
    parser = argparse.ArgumentParser(description="Check S02 feasible initialization")
    parser.add_argument("--check", action="store_true", required=True, help="run S02 tests")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1,600 sampled cases")
    parser.add_argument("--audit", action="store_true", help="audit frozen starts on independent fading")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.audit and not (args.controlled or args.sampled):
        parser.error("--audit needs --controlled or --sampled")
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        parser.error("Expected experiments/ris_noma_step1/ao_sca under the project root")

    # Kiem tra S02 rieng de giu nguyen lenh va bo kiem thu cua S01.
    rt = open_runtime(ROOT)
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s02"))
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise SystemExit("S02 CHECK FAILED")
    print("S02 CHECK PASSED", flush=True)

    # Ghi ca chi phi khoi tao va danh tinh tep de doi chieu cac lan chay.
    sources = [HERE / n for n in ("initializer.py", "run_s02.py", "bounds.py", "evaluator.py")]
    report = dict(stage="S02", scope="initialization_only", s01=CONFIG, options=vars(args),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  tests_passed=result.testsRun, fractions=S_FRACTIONS, max_halvings=MAX_HALVINGS,
                  search_n=P["samples"]["search"], test_n=P["samples"]["test"] if args.audit else 0,
                  dep_margin=P["dep_search_margin"],
                  source_sha256_lf={p.name: digest(p, text=True) for p in sources})
    if args.controlled or args.sampled:
        report.update(run_cases(rt, args))

    # Luu rieng bao cao S02 va khong ghi de ket qua cu.
    output = ROOT / "results" / "ao_sca_baseline"
    if output.resolve() != output:
        raise ValueError("Unexpected output directory redirection")
    target = output / datetime.now(timezone.utc).strftime("S02_%Y%m%d_%H%M%S_%fZ") / "summary.json"
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    target.parent.mkdir(parents=True, exist_ok=False)
    target.write_text(payload + "\n", encoding="utf-8")
    print("Report:", target)
    print("S02 COMPLETE")


if __name__ == "__main__":
    main()
