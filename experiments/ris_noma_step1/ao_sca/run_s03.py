"""S03. So sanh diem khoi tao va ket qua SCA khi giu co dinh s."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import platform
from statistics import mean
import sys
from time import perf_counter
import unittest

# Nap ma nguon du an tu vi tri cua tep nay.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.bounds import CONFIG
from ao_sca.evaluator import Evaluator
from ao_sca.initializer import initialize
from ao_sca.run_s02 import _batch, _jobs
from ao_sca.sca import Settings, solve_fixed_s
from compact12.testing.design import COUNTS
from physics_update.runtime import digest
from physics_update.v2.scenario import P, fading, layout_for, open_runtime, search_context


def _search(job, rt, settings):
    record, k, points = job
    ctx = search_context(rt, record, k)
    rows = []
    for part, case in points:
        # Khoi tao tu S02, khong doc nhan, trong so mang hay ket qua test.
        ev = Evaluator(rt, *ctx, case)
        start = perf_counter()
        init = initialize(ev)
        init_time = perf_counter() - start
        row = dict(part=part, layout_id=record["layout_id"], k=k, case=case,
                   search_key=ev.bank.key, order=ev.order.tolist(), bounds=ev.domain.array().tolist(),
                   found=init.found, init_evaluations=init.evaluations, rate_calls=init.rate_calls,
                   seconds_init=init_time)
        rows.append(row)
        if not init.found:
            row.update(stop="no_start", init_attempts=init.attempts)
            continue

        # Do rieng phan SCA, gom ca viec tinh U va kiem tra lai diem dau.
        start = perf_counter()
        result = solve_fixed_s(ev, init.allocation, settings)
        seconds = perf_counter() - start
        if (init.allocation[-1] != result.allocation[-1] or not result.outcome.feasible
                or result.outcome.score < init.outcome.score):
            raise ArithmeticError("Invalid fixed-s SCA result")
        row.update(initial=init.allocation, allocation=result.allocation,
                   rb_initial=init.outcome.score, rb_search=result.outcome.score,
                   dep_initial=init.outcome.metrics["dep_min"], search=result.outcome.metrics,
                   updates=result.updates, iterations=len(result.trace), stop=result.stop,
                   evaluations=result.evaluations, seconds_sca=seconds,
                   seconds_total=init_time + seconds)
        # Giu lich su chi tiet cho 19 ca co kiem soat de giai thich tung buoc.
        if part == "controlled":
            row["trace"] = result.trace
    return rows


def _audit(rows, rt):
    # Dung chung 100.000 mau moi va thu tu SIC da chot cho ca S02 va S03.
    first = rows[0]
    c, layout = layout_for(rt, first["layout_id"], first["k"])
    bank = fading(rt, c, layout, "test")
    for row in rows:
        if not row["found"]:
            continue
        if bank.key == row["search_key"] or (row["layout_id"], row["k"]) != bank.key[1:3]:
            raise ValueError("Invalid test bank")
        ev = Evaluator(rt, c, layout, bank, np.asarray(row["order"]), row["case"])
        if ev.domain.array().tolist() != row["bounds"]:
            raise ValueError("Inconsistent search and test domains")
        row["initial_audit"] = ev.assess(row["initial"])
        row["audit"] = ev.assess(row["allocation"])
    return rows


def _summary(rows, audit):
    found = [r for r in rows if r["found"]]
    stats = dict(cases=len(rows), found=len(found), no_start=len(rows) - len(found),
                 improved=sum(r["rb_search"] > r["rb_initial"] for r in found),
                 stops=dict(Counter(r["stop"] for r in rows)),
                 init_evaluations=sum(r["init_evaluations"] for r in rows),
                 sca_evaluations=sum(r["evaluations"] for r in found))
    if found:
        stats.update(mean_search_initial=mean(r["rb_initial"] for r in found),
                     mean_search_final=mean(r["rb_search"] for r in found),
                     mean_updates=mean(r["updates"] for r in found))
    if audit:
        # Ty le dat dung toan bo ca. Chi so sanh toc do tren giao hai tap dat.
        paired = [r for r in found if r["initial_audit"]["passed"] and r["audit"]["passed"]]
        failures = Counter(key for r in found for key in r["audit"]["failed"])
        stats.update(audited=len(found), initial_passed=sum(r["initial_audit"]["passed"] for r in found),
                     passed=sum(r["audit"]["passed"] for r in found), failed_checks=dict(failures),
                     paired=len(paired))
        if paired:
            stats.update(paired_initial_rb=mean(r["initial_audit"]["bob_rate"] for r in paired),
                         paired_final_rb=mean(r["audit"]["bob_rate"] for r in paired))
    return stats


def run_cases(rt, args, settings):
    jobs, layouts = _jobs(rt, args.controlled, args.sampled)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        solve = partial(_search, settings=settings)
        groups = _batch(pool, solve, jobs, rt, "Fixed-s SCA")
        # Chi sinh mau kiem dinh sau khi toan bo nghiem da duoc chot.
        if args.audit:
            groups = _batch(pool, _audit, groups, rt, "Independent audit")
    rows = [r for group in groups for r in group]
    summary = {}
    for part, expected in (("controlled", 19), ("sampled", 1600)):
        if not getattr(args, part):
            continue
        batch = [r for r in rows if r["part"] == part]
        ids = {(r["layout_id"], r["k"], r["case"]["case_index"]) for r in batch}
        if len(batch) != expected or len(ids) != expected:
            raise ValueError(f"Missing or duplicate {part} cases")
        stats = _summary(batch, args.audit)
        stats["by_k"] = {str(k): _summary([r for r in batch if r["k"] == k], args.audit)
                         for k in COUNTS}
        summary[part] = stats
        print(f"{part}: starts {stats['found']}/{expected}, improved on search {stats['improved']}/{expected}")
        if args.audit:
            print(f"  audit: S02 {stats['initial_passed']}/{expected}, S03 {stats['passed']}/{expected}")
            if stats["paired"]:
                print(f"  same {stats['paired']} passing cases: Rb {stats['paired_initial_rb']:.6f}"
                      f" -> {stats['paired_final_rb']:.6f} bit/s/Hz")
            print(f"  failed checks: {stats['failed_checks']}")
    return dict(layouts=layouts, summary=summary, cases=rows)


def _csv_row(r):
    # Tach ro ket qua tim kiem va kiem dinh trong bang theo tung tinh huong.
    y = r.get("allocation")
    initial, final = r.get("initial_audit", {}), r.get("audit", {})
    return dict(part=r["part"], layout_id=r["layout_id"], k=r["k"], **r["case"],
                stop=r["stop"], s=y[-1] if y else None, mb_initial=r["initial"][0] if y else None,
                mb_final=y[0] if y else None, updates=r.get("updates"), init_evals=r["init_evaluations"],
                sca_evals=r.get("evaluations"), seconds_init=r["seconds_init"],
                seconds_sca=r.get("seconds_sca"), seconds_total=r.get("seconds_total"),
                rb_search_initial=r.get("rb_initial"), rb_search_final=r.get("rb_search"),
                rb_test_initial=initial.get("bob_rate"), rb_test_final=final.get("bob_rate"),
                passed_initial=initial.get("passed"), passed_final=final.get("passed"),
                dep_empirical=final.get("dep_empirical"), outage=final.get("bob_outage"),
                min_public_rate=min(final["public_rates_sic"]) if final else None,
                failed="|".join(final.get("failed", [])))


def main():
    parser = argparse.ArgumentParser(description="S03 | Fixed-s SCA with independent audit")
    parser.add_argument("--check", action="store_true", required=True, help="run S03 tests")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1,600 sampled cases")
    parser.add_argument("--audit", action="store_true", help="audit both frozen allocations")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.audit and not (args.controlled or args.sampled):
        parser.error("--audit needs --controlled or --sampled")
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        parser.error("Expected experiments/ris_noma_step1/ao_sca under the project root")

    # Xac minh ma vat ly va chay bo kiem thu rieng cua S03.
    rt = open_runtime(ROOT)
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s03"))
    tests = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not tests.wasSuccessful() or not tests.testsRun or tests.skipped:
        raise SystemExit("S03 CHECK FAILED")
    print("S03 CHECK PASSED", flush=True)

    settings = Settings()
    files = ("bounds.py", "evaluator.py", "initializer.py", "run_s02.py", "sca.py", "run_s03.py")
    report = dict(stage="S03", scope="fixed_s_only", s01=CONFIG, options=vars(args),
                  settings=asdict(settings), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, tests_passed=tests.testsRun,
                  search_n=P["samples"]["search"], test_n=P["samples"]["test"] if args.audit else 0,
                  dep_margin=P["dep_search_margin"],
                  source_sha256_lf={name: digest(HERE / name, text=True) for name in files})
    if args.controlled or args.sampled:
        report.update(run_cases(rt, args, settings))

    # Moi lan chay co thu muc rieng ben ngoai ma nguon.
    output = ROOT / "results" / "ao_sca_baseline"
    if output.resolve() != output:
        raise ValueError("Unexpected output directory redirection")
    folder = output / datetime.now(timezone.utc).strftime("S03_%Y%m%d_%H%M%S_%fZ")
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    if report.get("cases"):
        rows = [_csv_row(row) for row in report["cases"]]
        with (folder / "cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (folder / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print("Report:", folder / "summary.json")
    print("S03 COMPLETE")


if __name__ == "__main__":
    main()
