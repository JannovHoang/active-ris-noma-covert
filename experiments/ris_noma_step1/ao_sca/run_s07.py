"""S07. Doi chieu bao cao S05, S06 va tuy chon do thoi gian rieng."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import unittest

# Gioi han so luong tinh toan cho phep do tuan tu truoc khi nap NumPy.
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__" and "--timing" in sys.argv:
    for var in THREAD_VARS:
        os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "results" / "ao_sca_baseline"
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.compare_s07 import load, reconcile, summarize
from ao_sca.run_s05 import _write_csv
from ao_sca.timing_s07 import benchmark, timing_summary
from physics_update.runtime import digest
from physics_update.v2.scenario import open_runtime


def _folder(name, stage):
    # Chi nhan ten thu muc cua lan chay da chon, khong tu doan theo ngay.
    path = BASE / name
    if (not name.startswith(stage + "_") or path.parent != BASE or path.resolve() != path
            or not (path / "summary.json").is_file()):
        raise ValueError(f"Expected a completed {stage} folder under {BASE}: {name}")
    return path


def _check_timing_code(a, b):
    # Bao cao van doc duoc tren may khac. Khi do lai phai dung cung ma bo giai.
    for name in ("ao.py", "sca.py", "brent.py", "initializer.py", "bounds.py",
                 "evaluator.py", "run_s02.py"):
        if digest(HERE / name, text=True) != a["source_sha256_lf"][name]:
            raise ValueError(f"Source changed since S05: {name}")
    for name, value in b["source_sha256_lf"].items():
        path = ROOT / name
        if path.resolve() != path or ROOT not in path.parents or digest(path, text=True) != value:
            raise ValueError(f"Source changed since S06: {name}")


def _show(table):
    for r in table:
        if r["k"] not in ("all", "6"):
            continue
        rate = r["mean_rb_common"]
        text = "n/a" if rate is None else f"{rate:.9f}"
        print(f"{r['part']} | K={r['k']} | {r['method']}: {r['passed']}/{r['attempts']}"
              f" ({r['pass_percent']:.4f}%), Rb={text} on {r['common_cases']} common cases,"
              f" QoS fails={r['failed_qos']}, DEP fails={r['failed_dep']}", flush=True)


def run(args, tests):
    s05, s06 = _folder(args.s05, "S05"), _folder(args.s06, "S06")
    parts = [name for name in ("controlled", "sampled") if getattr(args, name)]
    groups, a, b, sources = load(s05, s06, parts)
    table, paired, trials = summarize(groups)
    reconcile(table, a, b)
    print(f"Matched {len(paired)} cases and {len(trials)} audited runs.")
    _show(table)

    # Khong so truc tiep dong ho tu S05 (threads) va S06 (processes).
    timing, times = None, []
    if args.timing:
        _check_timing_code(a, b)
        times = benchmark(open_runtime(ROOT))
        timing = timing_summary(times)
        for name, item in timing.items():
            print(f"Controlled timing | {name}: {item['mean_seconds']:.6f} s/run,"
                  f" ratio to AO = {item['ratio_to_ao']:.3f}")

    # Luu bao cao moi. Cac file goc chi duoc doc.
    folder = BASE / datetime.now(timezone.utc).strftime("S07_%Y%m%d_%H%M%S_%fZ")
    folder.mkdir(exist_ok=False)
    files = {"comparison.csv": table, "paired_cases.csv": paired,
             "failures.csv": [t for t in trials if not t["passed"] or not t["feasible"]]}
    if times:
        files["timing.csv"] = times
    for name, rows in files.items():
        _write_csv(folder / name, rows)
    names = ("compare_s07.py", "timing_s07.py", "run_s07.py", "tests/s07/test_comparison.py")
    report = dict(
        stage="S07", report_schema="S07.1", tests_passed=tests, options=vars(args),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        source_sha256_lf={n: digest(HERE / n, text=True) for n in names},
        inputs_sha256=sources, matched_cases=len(paired), audit_runs=len(trials),
        metrics=dict(AO="AO-SCA-Brent, final S05 solution",
                     pass_percent="All audited runs per solver, including search infeasible runs",
                     common="AO passes and at least one seed passes for EACH PSO method",
                     strict="AO and all six PSO runs pass",
                     mean_rb="bit/s/Hz, average passed seeds per case, then equal case weights",
                     failures="Search infeasible OR audit failed. Negative slack means deficit",
                     evaluations="Full S01 calls only. AO has additional inner computations",
                     timing="Controlled only, single process, mean per solve including initialization."
                            " Excludes channel generation, evaluator setup, audit and file I/O"),
        comparison=table, controlled_timing=timing,
        reports_sha256={n: digest(folder / n) for n, rows in files.items() if rows})
    path = folder / "summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Report:", path)
    print("S07 COMPLETE")


def main():
    parser = argparse.ArgumentParser(description="S07 | Paired comparison of S05 and S06.2")
    parser.add_argument("--check", action="store_true", required=True, help="run S07 unit tests")
    parser.add_argument("--s05", help="S05 folder name, under results/ao_sca_baseline")
    parser.add_argument("--s06", help="S06 folder name, under results/ao_sca_baseline")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1600 cases on 40 layouts")
    parser.add_argument("--timing", action="store_true", help="replay the 19 controlled searches only")
    args = parser.parse_args()
    if args.timing and not args.controlled:
        parser.error("--timing needs --controlled")
    if args.s05 or args.s06 or args.controlled or args.sampled:
        if not (args.s05 and args.s06 and (args.controlled or args.sampled)):
            parser.error("Supply --s05 and --s06 and select --controlled and/or --sampled")
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s07"))
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise SystemExit("S07 CHECK FAILED")
    print("S07 CHECK PASSED", flush=True)
    if args.s05:
        try:
            run(args, result.testsRun)
        except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as err:
            raise SystemExit(f"S07 STOPPED: {err}") from err


if __name__ == "__main__":
    main()
