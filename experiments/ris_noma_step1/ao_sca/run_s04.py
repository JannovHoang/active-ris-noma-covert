"""S04. So sanh nghiem S03 voi mot lan cap nhat s bang Brent va thu ngan buoc."""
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

# Chay truc tiep tu thu muc du an nhu S01-S03.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.bounds import CONFIG
from ao_sca.brent import Settings, solve_fixed_m
from ao_sca.evaluator import Evaluator
from ao_sca.initializer import initialize
from ao_sca.run_s02 import _batch, _jobs
from ao_sca.run_s03 import _audit
from ao_sca.sca import Settings as ScaSettings, solve_fixed_s
from compact12.testing.design import COUNTS
from physics_update.runtime import digest
from physics_update.v2.scenario import P, open_runtime, search_context


def _search(job, rt, settings):
    record, k, points = job
    ctx = search_context(rt, record, k)
    rows = []
    for part, case in points:
        # Tai tao diem dau tren 10.000 mau tim kiem, khong doc bao cao S03.
        ev = Evaluator(rt, *ctx, case)
        start = perf_counter()
        init = initialize(ev)
        after_init = perf_counter()
        row = dict(part=part, layout_id=record["layout_id"], k=k, case=case,
                   search_key=ev.bank.key, order=ev.order.tolist(), bounds=ev.domain.array().tolist(),
                   found=init.found, init_evaluations=init.evaluations, rate_calls=init.rate_calls,
                   seconds_init=after_init - start)
        rows.append(row)
        if not init.found:
            row.update(stop="no_start", init_attempts=init.attempts)
            continue

        # Mot lan SCA toi uu m, sau do mot lan toi uu s. Chua lap AO.
        sca = solve_fixed_s(ev, init.allocation)
        after_sca = perf_counter()
        result = solve_fixed_m(ev, sca.allocation, settings)
        end = perf_counter()
        if (result.allocation[:-1] != sca.allocation[:-1] or not result.outcome.feasible
                or result.outcome.score < sca.outcome.score):
            raise ArithmeticError("Invalid fixed-m result")

        # Giao dien kiem dinh chung: initial la S03, allocation la S04.
        row.update(initial=sca.allocation, allocation=result.allocation,
                   rb_initial=sca.outcome.score, rb_search=result.outcome.score,
                   initial_search=sca.outcome.metrics, search=result.outcome.metrics,
                   sca_evaluations=sca.evaluations, sca_stop=sca.stop,
                   proposal=asdict(result.proposal), stop=result.stop, evaluations=result.evaluations,
                   seconds_sca=after_sca - after_init, seconds_s04=end - after_sca,
                   seconds_total=end - start, trace=result.trace)
    return rows


def _summary(rows, audit):
    found = [r for r in rows if r["found"]]
    stats = dict(cases=len(rows), found=len(found), no_start=len(rows) - len(found),
                 improved=sum(r["rb_search"] > r["rb_initial"] for r in found),
                 stops=dict(Counter(r["stop"] for r in rows)),
                 proposals=dict(Counter(r["proposal"]["mode"] for r in found)),
                 backtracked=sum(len(r["trace"]) > 1 for r in found),
                 init_evaluations=sum(r["init_evaluations"] for r in rows),
                 sca_evaluations=sum(r["sca_evaluations"] for r in found),
                 s04_evaluations=sum(r["evaluations"] for r in found),
                 derivative_calls=sum(r["proposal"]["derivative_calls"] for r in found))
    if found:
        stats.update(mean_search_initial=mean(r["rb_initial"] for r in found),
                     mean_search_final=mean(r["rb_search"] for r in found),
                     mean_search_gain=mean(r["rb_search"] - r["rb_initial"] for r in found))
    if audit:
        # Ghi nhan ca hai chieu thay doi trang thai. Khong loai ca rot khi tinh ty le dat.
        paired = [r for r in found if r["initial_audit"]["passed"] and r["audit"]["passed"]]
        before = sum(r["initial_audit"]["passed"] for r in found)
        after = sum(r["audit"]["passed"] for r in found)
        failures = Counter(key for r in found for key in r["audit"]["failed"])
        stats.update(audited=len(found), initial_passed=before, passed=after, paired=len(paired),
                     lost=before - len(paired), gained=after - len(paired), failed_checks=dict(failures))
        # R_b trung binh chi duoc so sanh tren cac tinh huong ca hai nghiem deu dat.
        if paired:
            stats.update(paired_initial_rb=mean(r["initial_audit"]["bob_rate"] for r in paired),
                         paired_final_rb=mean(r["audit"]["bob_rate"] for r in paired),
                         paired_gain=mean(r["audit"]["bob_rate"] - r["initial_audit"]["bob_rate"]
                                          for r in paired))
    return stats


def run_cases(rt, args, settings):
    jobs, layouts = _jobs(rt, args.controlled, args.sampled)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        groups = _batch(pool, partial(_search, settings=settings), jobs, rt, "Fixed-m Brent")
        # Chi sau khi chot tat ca nghiem moi sinh mau doc lap cho ca hai phuong an.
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
        print(f"  proposals: {stats['proposals']}, backtracked: {stats['backtracked']}")
        if args.audit:
            print(f"  audit: S03 {stats['initial_passed']}/{expected}, S04 {stats['passed']}/{expected}"
                  f" (lost {stats['lost']}, gained {stats['gained']})")
            if stats["paired"]:
                print(f"  same {stats['paired']} passing cases: Rb {stats['paired_initial_rb']:.9f}"
                      f" -> {stats['paired_final_rb']:.9f} bit/s/Hz, delta {stats['paired_gain']:+.4e}")
            print(f"  failed checks: {stats['failed_checks']}")
    return dict(layouts=layouts, summary=summary, cases=rows)


def _csv_row(r):
    # Moi dong doi chieu truoc va sau khi thay s tren cung tinh huong.
    initial, final = r.get("initial_audit", {}), r.get("audit", {})
    y, proposal = r.get("allocation"), r.get("proposal", {})
    return dict(part=r["part"], layout_id=r["layout_id"], k=r["k"], **r["case"],
                stop=r["stop"], mb=y[0] if y else None, s_s03=r["initial"][-1] if y else None,
                s_proposed=proposal.get("s"), mode=proposal.get("mode"), s_s04=y[-1] if y else None,
                derivative_calls=proposal.get("derivative_calls"), init_evals=r["init_evaluations"],
                sca_evals=r.get("sca_evaluations"), s04_evals=r.get("evaluations"),
                seconds_init=r["seconds_init"], seconds_sca=r.get("seconds_sca"),
                seconds_s04=r.get("seconds_s04"), seconds_total=r.get("seconds_total"),
                rb_search_s03=r.get("rb_initial"), rb_search_s04=r.get("rb_search"),
                rb_test_s03=initial.get("bob_rate"), rb_test_s04=final.get("bob_rate"),
                passed_s03=initial.get("passed"), passed_s04=final.get("passed"),
                dep_empirical=final.get("dep_empirical"), outage=final.get("bob_outage"),
                min_public_rate=min(final["public_rates_sic"]) if final else None,
                failed_s03="|".join(initial.get("failed", [])), failed_s04="|".join(final.get("failed", [])))


def main():
    parser = argparse.ArgumentParser(description="S04 | Optimize s at fixed Alice shares")
    parser.add_argument("--check", action="store_true", required=True, help="run S04 tests")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1,600 sampled cases")
    parser.add_argument("--audit", action="store_true", help="audit both frozen allocations")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if args.audit and not (args.controlled or args.sampled):
        parser.error("--audit needs --controlled or --sampled")
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        parser.error("Expected experiments/ris_noma_step1/ao_sca under the project root")

    # Dung lai kiem tra ma nguon vat ly va tach bo kiem thu cua S04.
    rt = open_runtime(ROOT)
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s04"))
    tests = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not tests.wasSuccessful() or not tests.testsRun or tests.skipped:
        raise SystemExit("S04 CHECK FAILED")
    print("S04 CHECK PASSED", flush=True)

    settings = Settings()
    files = ("bounds.py", "evaluator.py", "initializer.py", "run_s02.py", "sca.py",
             "run_s03.py", "brent.py", "run_s04.py", "tests/s04/test_brent.py")
    report = dict(stage="S04", scope="one_fixed_m_step_after_s03", initial_stage="S03",
                  s01=CONFIG, options=vars(args), sca_settings=asdict(ScaSettings()),
                  settings=asdict(settings), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, tests_passed=tests.testsRun,
                  search_n=P["samples"]["search"], test_n=P["samples"]["test"] if args.audit else 0,
                  dep_margin=P["dep_search_margin"], qos_margin=P["qos_search_margin"],
                  source_sha256_lf={name: digest(HERE / name, text=True) for name in files})
    if args.controlled or args.sampled:
        report.update(run_cases(rt, args, settings))

    # Moi lan chay ghi bao cao vao thu muc rieng da duoc Git bo qua.
    output = ROOT / "results" / "ao_sca_baseline"
    if output.resolve() != output:
        raise ValueError("Unexpected output directory redirection")
    folder = output / datetime.now(timezone.utc).strftime("S04_%Y%m%d_%H%M%S_%fZ")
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
    print("S04 COMPLETE")


if __name__ == "__main__":
    main()
