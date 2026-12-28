"""S01. Chay tu thu muc goc voi --check, tuy chon --reference va --all-bounds."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import platform
import sys
import unittest

# Tim cac goi vat ly tu vi tri cua tep run.py.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.bounds import CONFIG, allocation_domain, physical_checks
from ao_sca.evaluator import Evaluator
from compact12.testing.design import COUNTS, FIRST, NUMBER, grid
from physics_update.allocations import decode
from physics_update.radio import RadioState
from physics_update.v2.evaluator import Evaluator as Legacy
from physics_update.v2.radio import powers
from physics_update.v2.scenario import (P, accepted_layouts, cases, fading, layout_for,
                                         open_runtime, screen, search_context)
from physics_update.v2.search import solve


def check_sampled_bounds(rt):
    """Kiem tra bon goc cua mien cong suat, khong thuc hien toi uu tren 1.600 ca."""
    records = []
    # Lap lai quy trinh sang loc bo tri cua tap kiem thu T13.
    accepted = accepted_layouts(rt, FIRST, FIRST + 1000, COUNTS, NUMBER, records.append)
    count = 0
    for record in accepted:
        lid = record["layout_id"]
        for k in COUNTS:
            c, layout = layout_for(rt, lid, k)
            for point in cases(lid):
                cfg = dict(c, total_dbm=point["power_dbm"])
                state = RadioState.from_config(cfg, layout)
                d = allocation_domain(cfg, layout)
                # Thu bon goc (m_b, s), chia deu cong suat con lai cho K luong.
                for b, r in product((0., 1.), repeat=2):
                    z = np.r_[b, np.arange(1, k) / k, r]
                    y = decode(z, np.arange(k), d)
                    flags = physical_checks(powers(state, y[-1]), y, d)
                    if not all(flags.values()):
                        raise ValueError(f"Power checks failed: {lid=} {k=} {point=} {flags=}")
                count += 1
    if count != 1600 or len(records) != 44:
        raise ValueError(f"Unexpected experiment design: {count} cases, {len(records)} layouts")
    print(f"Power bounds only: {len(accepted)}/{len(records)} layouts, {count} cases, {4*count} corners OK")
    return dict(layouts_screened=len(records), layout_ids=[r["layout_id"] for r in accepted],
                cases=count, corners=4*count, scope="physical_bounds_only")


def reference(rt):
    """Mot ca trong README. Doi chieu cung mau, cung seed, cung ngan sach."""
    ref = CONFIG["reference"]
    lid, k = ref["layout_id"], ref["k"]
    case = {key: ref[key] for key in ("case_index", "power_dbm", "xi")}
    if case not in grid()[k] or lid != FIRST:
        raise ValueError("Reference does not match the original controlled experiment")
    record = screen(rt, lid, COUNTS)
    args = search_context(rt, record, k)
    c, layout, search_bank, order = args
    # Hai bo can dung chung bo tri, mau kenh va thu tu SIC.
    evaluators = {"legacy": Legacy(rt, *args, case), "chapter3": Evaluator(rt, *args, case)}
    budget = P["pso"]["swarm_size"] * P["pso"]["sweeps"]
    seeds = P["evaluation_seeds"]
    print(f"PSO reference: layout={lid}, K={k}, {case}, evaluations/run={budget}", flush=True)
    runs = {}
    # Hoan tat tim kiem truoc khi sinh mau kiem dinh.
    for label, ev in evaluators.items():
        runs[label] = [solve(ev, seed, budget) for seed in seeds]
        print(f"{label} search completed for {seeds}", flush=True)
    # Kiem tra tung cap lan chay co cung seed va ngan sach danh gia.
    for old, new in zip(runs["legacy"], runs["chapter3"], strict=True):
        for key in ("order", "initial_entropy", "update_entropy", "search_entropy", "budget"):
            if old[key] != new[key]:
                raise ValueError("Inconsistent comparison: " + key)
    # Hai phuong an dung cung tap mau kiem dinh doc lap voi tim kiem.
    test_bank = fading(rt, c, layout, "test")
    auditors = {"legacy": Legacy(rt, c, layout, test_bank, order, case),
                "chapter3": evaluators["chapter3"].for_test(test_bank)}
    result = dict(layout_id=lid, k=k, case=case, budget=budget, sic_order_1based=(order+1).tolist(),
                  search_key=search_bank.key, test_key=test_bank.key, search_n=len(search_bank.h_tilde),
                  test_n=len(test_bank.h_tilde))
    for label, ev in evaluators.items():
        rows = []
        for run in runs[label]:
            a = auditors[label].assess(run["allocation"])
            rows.append(dict(seed=run["seed"], allocation=a["allocation"],
                             search_feasible=run["search_feasible"], search_dep=run["search_dep"],
                             rb=a["bob_rate"], public_rates_sic=a["public_rates_sic"],
                             outage=a["bob_outage"], dep_empirical=a["dep_empirical"],
                             passed=a["passed"], failed=a["failed"]))
        # Chi tinh trung binh R_b tren cac lan vuot qua kiem dinh.
        passed = [r["rb"] for r in rows if r["passed"]]
        mean = float(np.mean(passed)) if passed else None
        result[label] = dict(bounds=ev.domain.to_dict(), trials=rows, passed=len(passed), mean_rb=mean)
        print(f"{label}: {len(passed)}/{len(rows)} passed, mean Rb = {mean} bit/s/Hz")
    # Doi chieu rieng PSO goc voi so lieu lam tron trong README.
    base = result["legacy"]
    match = (base["passed"] == ref["legacy_passes"] and base["mean_rb"] is not None
             and round(base["mean_rb"], 6) == ref["legacy_rate_6dp"])
    result["legacy_matches_readme_6dp"] = match
    if not match:
        print("WARNING: legacy PSO differs from README. Check the environment and report.")
    return result


def main():
    parser = argparse.ArgumentParser(description="S01 | shared Chapter 3 bounds and evaluator")
    parser.add_argument("--check", required=True, action="store_true", help="run S01 tests")
    parser.add_argument("--reference", action="store_true", help="also run 2 x 3 full PSO trials")
    parser.add_argument("--all-bounds", action="store_true", help="also check 1,600 power domains")
    args = parser.parse_args()
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        parser.error("Expected experiments/ris_noma_step1/ao_sca under the repository root")
    print("S01 | Chapter 3 |", ROOT, flush=True)
    # Xac minh cac tep vat ly goc truoc khi chay kiem thu.
    rt = open_runtime(ROOT)
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0 or result.skipped:
        raise SystemExit("S01 CHECK FAILED")
    report = dict(config=CONFIG, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, tests_passed=result.testsRun)
    if args.reference:
        report["reference"] = reference(rt)
    if args.all_bounds:
        report["sampled_bounds"] = check_sampled_bounds(rt)
    # Luu bao cao rieng theo thoi gian UTC de giu ket qua cac lan truoc.
    output = ROOT / "results" / "ao_sca_baseline"
    if output.resolve() != output:
        raise ValueError("Unexpected output directory redirection")
    now = datetime.now(timezone.utc)
    target = output / now.strftime("S01_%Y%m%d_%H%M%S_%fZ") / "summary.json"
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    target.parent.mkdir(parents=True, exist_ok=False)
    target.write_text(payload + "\n", encoding="utf-8")
    print("Report:", target)
    print("S01 CHECK PASSED")


if __name__ == "__main__":
    main()
