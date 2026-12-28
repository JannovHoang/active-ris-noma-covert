"""S05. So sanh vong dau S04 va nghiem cuoi AO-SCA-Brent tren cung tinh huong."""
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

# Nap ma nguon tu du an, dung chung quy uoc thu muc voi S01-S04.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.ao import Settings, solve_ao
from ao_sca.bounds import CONFIG
from ao_sca.evaluator import Evaluator
from ao_sca.run_s02 import _batch, _jobs
from ao_sca.run_s03 import _audit
from compact12.testing.design import COUNTS
from physics_update.runtime import digest
from physics_update.v2.scenario import P, open_runtime, search_context


def _search(job, rt, settings):
    record, k, points = job
    ctx = search_context(rt, record, k)
    rows = []
    for part, case in points:
        # Thoi gian giai gom S02 va tat ca cac vong AO, khong gom sinh kenh hay audit.
        ev = Evaluator(rt, *ctx, case)
        start = perf_counter()
        result = solve_ao(ev, settings)
        seconds = perf_counter() - start
        trace = result.trace
        row = dict(part=part, layout_id=record["layout_id"], k=k, case=case,
                   order=ev.order.tolist(), bounds=ev.domain.array().tolist(), search_key=ev.bank.key,
                   found=result.found, stop=result.stop, rounds=len(trace), trace=trace,
                   seconds_total=seconds, init_evaluations=result.start.evaluations,
                   rate_calls=result.start.rate_calls, derivative_calls=result.derivative_calls,
                   sca_evaluations=sum(t["sca_evaluations"] for t in trace),
                   brent_evaluations=sum(t["brent_evaluations"] for t in trace),
                   evaluations=result.evaluations)
        rows.append(row)
        if not result.found:
            row["init_attempts"] = result.start.attempts
            continue

        # initial la ket qua cua vong thu nhat (S04), allocation la ket qua S05.
        first = result.first
        row.update(start=result.start.allocation, rb_start=result.start.outcome.score,
                   initial=first.allocation, rb_initial=first.outcome.score,
                   initial_search=first.outcome.metrics, allocation=result.allocation,
                   rb_search=result.outcome.score, search=result.outcome.metrics)
    return rows


def _summary(rows, audit):
    found = [r for r in rows if r["found"]]
    stats = dict(cases=len(rows), found=len(found), no_start=len(rows) - len(found),
                 improved=sum(r["rb_search"] > r["rb_initial"] for r in found),
                 stops=dict(Counter(r["stop"] for r in rows)),
                 round_counts=dict(sorted(Counter(r["rounds"] for r in found).items())))
    # Dem rieng chi phi danh gia S01, giai QoS khoi tao va tinh dao ham R_b.
    for key in ("init_evaluations", "sca_evaluations", "brent_evaluations", "evaluations",
                "rate_calls", "derivative_calls"):
        stats[key] = sum(r[key] for r in rows)
    if found:
        stats.update(mean_rounds=mean(r["rounds"] for r in found),
                     max_rounds=max(r["rounds"] for r in found),
                     mean_search_initial=mean(r["rb_initial"] for r in found),
                     mean_search_final=mean(r["rb_search"] for r in found),
                     mean_search_gain=mean(r["rb_search"] - r["rb_initial"] for r in found))
    if audit:
        # Tinh ty le dat tren toan bo nhom, toc do tren giao hai tap dat.
        paired = [r for r in found if r["initial_audit"]["passed"] and r["audit"]["passed"]]
        before = sum(r["initial_audit"]["passed"] for r in found)
        after = sum(r["audit"]["passed"] for r in found)
        failures = Counter(key for r in found for key in r["audit"]["failed"])
        stats.update(audited=len(found), initial_passed=before, passed=after, paired=len(paired),
                     lost=before - len(paired), gained=after - len(paired), failed_checks=dict(failures))
        if paired:
            stats.update(paired_initial_rb=mean(r["initial_audit"]["bob_rate"] for r in paired),
                         paired_final_rb=mean(r["audit"]["bob_rate"] for r in paired),
                         paired_gain=mean(r["audit"]["bob_rate"] - r["initial_audit"]["bob_rate"]
                                          for r in paired))
    return stats


def run_cases(rt, args, settings):
    jobs, layouts = _jobs(rt, args.controlled, args.sampled)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        groups = _batch(pool, partial(_search, settings=settings), jobs, rt, "AO-SCA-Brent")
        # Sau khi chot moi nghiem, kiem dinh S04 va S05 tren cung 100.000 mau moi.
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
        print(f"{part}: starts {stats['found']}/{expected}, improved over S04 on search"
              f" {stats['improved']}/{expected}")
        if stats["found"]:
            print(f"  AO rounds: mean {stats['mean_rounds']:.3f}, max {stats['max_rounds']}"
                  f", stops: {stats['stops']}")
        if args.audit:
            print(f"  audit: S04 {stats['initial_passed']}/{expected}, S05 {stats['passed']}/{expected}"
                  f" (lost {stats['lost']}, gained {stats['gained']})")
            if stats["paired"]:
                print(f"  same {stats['paired']} passing cases: Rb {stats['paired_initial_rb']:.9f}"
                      f" -> {stats['paired_final_rb']:.9f} bit/s/Hz, delta {stats['paired_gain']:+.4e}")
            print(f"  failed checks: {stats['failed_checks']}")
    return dict(layouts=layouts, summary=summary, cases=rows)


def _case_row(r):
    # Ghi tach biet ket qua tim kiem, kiem dinh va chi phi cua tung khoi.
    a, b = r.get("initial_audit", {}), r.get("audit", {})
    first, last = r.get("initial"), r.get("allocation")
    return dict(part=r["part"], layout_id=r["layout_id"], k=r["k"], **r["case"],
                stop=r["stop"], rounds=r["rounds"], mb_s04=first[0] if first else None,
                s_s04=first[-1] if first else None, mb_s05=last[0] if last else None,
                s_s05=last[-1] if last else None, rb_search_s02=r.get("rb_start"),
                rb_search_s04=r.get("rb_initial"), rb_search_s05=r.get("rb_search"),
                rb_test_s04=a.get("bob_rate"), rb_test_s05=b.get("bob_rate"),
                passed_s04=a.get("passed"), passed_s05=b.get("passed"),
                failed_s04="|".join(a.get("failed", [])), failed_s05="|".join(b.get("failed", [])),
                dep_empirical=b.get("dep_empirical"), outage=b.get("bob_outage"),
                min_public_rate=min(b["public_rates_sic"]) if b else None,
                init_evals=r["init_evaluations"], sca_evals=r["sca_evaluations"],
                brent_evals=r["brent_evaluations"], evaluations=r["evaluations"],
                rate_calls=r["rate_calls"], derivative_calls=r["derivative_calls"],
                seconds_total=r["seconds_total"])


def _round_rows(cases):
    # Mot dong cho moi vong da chay, khong noi dai duong hoi tu sau khi dung.
    for r in cases:
        for step in r["trace"]:
            values = dict(step)
            y = values.pop("allocation")
            yield dict(part=r["part"], layout_id=r["layout_id"], k=r["k"], **r["case"],
                       mb=y[0], s=y[-1], **values)


def _write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="S05 | Alternating SCA and Brent")
    parser.add_argument("--check", action="store_true", required=True, help="run S05 tests")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1,600 sampled cases")
    parser.add_argument("--audit", action="store_true", help="audit the first and last AO rounds")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.audit and not (args.controlled or args.sampled):
        parser.error("--audit needs --controlled or --sampled")
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        parser.error("Expected experiments/ris_noma_step1/ao_sca under the project root")

    # Xac minh ma vat ly va chay bo kiem thu rieng truoc khi do thuc nghiem.
    rt = open_runtime(ROOT)
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s05"))
    tests = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not tests.wasSuccessful() or not tests.testsRun or tests.skipped:
        raise SystemExit("S05 CHECK FAILED")
    print("S05 CHECK PASSED", flush=True)

    settings = Settings()
    files = ("bounds.py", "evaluator.py", "initializer.py", "run_s02.py", "sca.py",
             "run_s03.py", "brent.py", "ao.py", "run_s05.py", "tests/s05/test_ao.py")
    report = dict(stage="S05", scope="alternating_optimization", initial_stage="S04",
                  s01=CONFIG, settings=asdict(settings), options=vars(args),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  tests_passed=tests.testsRun, search_n=P["samples"]["search"],
                  test_n=P["samples"]["test"] if args.audit else 0,
                  dep_margin=P["dep_search_margin"], qos_margin=P["qos_search_margin"],
                  source_sha256_lf={name: digest(HERE / name, text=True) for name in files})
    if args.controlled or args.sampled:
        report.update(run_cases(rt, args, settings))

    # Ghi ket qua vao thu muc rieng trong results, khong ghi de du lieu cu.
    output = ROOT / "results" / "ao_sca_baseline"
    if output.resolve() != output:
        raise ValueError("Unexpected output directory redirection")
    folder = output / datetime.now(timezone.utc).strftime("S05_%Y%m%d_%H%M%S_%fZ")
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    if report.get("cases"):
        _write_csv(folder / "cases.csv", [_case_row(r) for r in report["cases"]])
        _write_csv(folder / "rounds.csv", list(_round_rows(report["cases"])))
    (folder / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print("Report:", folder / "summary.json")
    print("S05 COMPLETE")


if __name__ == "__main__":
    main()
