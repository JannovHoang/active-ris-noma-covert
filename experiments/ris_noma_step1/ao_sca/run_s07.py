"""S07.1. Bao cao toc do tung tinh huong va ty le dat tren tat ca luot."""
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
from ao_sca.timing_s07 import METHODS, benchmark, read_timing, timing_summary
from physics_update.runtime import digest, read_json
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


def _show(table, controlled):
    # Dong tong hop chi chua so luot va vi pham. Moi dong toc do co du dinh danh.
    for r in table:
        if r["k"] in ("all", "6"):
            print(f"{r['part']} | K={r['k']} | {r['method']}: {r['passed']}/{r['attempts']}"
                  f" ({r['pass_percent']:.4f}%), QoS fails={r['failed_qos']}, DEP fails={r['failed_dep']}")
    if not controlled:
        return
    print("Controlled | Rb in bit/s/Hz per case, sample SD in parentheses, [passed/attempts]")
    for c in controlled:
        fields = []
        for name in METHODS:
            rb, sd = c[name + "_rb"], c[name + "_std_rb"]
            value = "-" if rb is None else f"{rb:.6f}"
            if name != "AO":
                # Giu chu so co nghia neu do lech chuan nho hon 1e-6.
                value += " (-)" if sd is None else f" ({sd:.6g})"
            fields.append(f"{name} {value} [{c[name + '_passed']}/{c[name + '_attempts']}]")
        print(f"Layout {c['layout_id']} K={c['k']} case={c['case_index']} "
              f"{c['power_dbm']:g} dBm xi={c['xi']:.2f} | " + " | ".join(fields))


def run(args, tests, previous=None):
    s05, s06 = _folder(args.s05, "S05"), _folder(args.s06, "S06")
    parts = [name for name in ("controlled", "sampled") if getattr(args, name)]
    groups, a, b, sources = load(s05, s06, parts)
    table, paired, trials, controlled = summarize(groups)
    reconcile(table, a, b)
    print(f"Matched {len(paired)} cases and {len(trials)} audited runs.")
    _show(table, controlled)

    # Khong tu dong chay lai khi thieu du lieu do cu.
    times, mode = [], "off"
    if args.reuse_timing:
        old = _folder(args.reuse_timing, "S07")
        times = read_timing(old, previous, sources, controlled)
        mode = "reused"
        print(f"Reused {len(times)} timing rows from {old.name}. No solver replay.")
    elif args.timing:
        _check_timing_code(a, b)
        times = benchmark(open_runtime(ROOT))
        mode = "measured"
    timing = timing_summary(times) if times else None
    if timing:
        for name, item in timing.items():
            print(f"Controlled timing | {name}: {item['mean_seconds']:.6f} s/run,"
                  f" ratio to AO = {item['ratio_to_ao']:.3f}")

    # Luu bao cao rieng, giu nguyen S05, S06 va bao cao S07 cu.
    folder = BASE / datetime.now(timezone.utc).strftime("S07_1_%Y%m%d_%H%M%S_%fZ")
    folder.mkdir(exist_ok=False)
    files = {"comparison.csv": table, "paired_cases.csv": paired,
             "failures.csv": [t for t in trials if not t["passed"] or not t["feasible"]]}
    if controlled:
        # Dau gach ngang la khong co gia tri. JSON luu null de doc bang chuong trinh.
        files["controlled_rates.csv"] = [
            {key: "-" if value is None else value for key, value in c.items()} for c in controlled]
    if times:
        files["timing.csv"] = times
    for name, rows in files.items():
        _write_csv(folder / name, rows)
    names = ("compare_s07.py", "timing_s07.py", "run_s07.py", "tests/s07/test_comparison.py")
    report = dict(
        stage="S07", revision="S07.1", report_schema="S07.case_rates.v1",
        tests_passed=tests, options=vars(args), timing_mode=mode,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        source_sha256_lf={n: digest(HERE / n, text=True) for n in names},
        inputs_sha256=sources, matched_cases=len(paired), audit_runs=len(trials),
        metrics=dict(AO="AO-SCA-Brent, final S05 solution",
                     pass_percent="All audited runs per solver, including search infeasible runs",
                     controlled_rates="bit/s/Hz for one controlled case only. Use all passing audit"
                                      " runs per method. Sample SD requires at least two passes.",
                     failures="Search infeasible OR audit failed. Negative slack means deficit",
                     timing="Controlled only, single process, mean per solve including initialization."
                            " Excludes channel generation, evaluator setup, audit and file I/O."
                            " Timing repeats do not count as audit runs."),
        comparison=table, controlled_rates=controlled, controlled_timing=timing,
        reports_sha256={n: digest(folder / n) for n, rows in files.items() if rows})
    path = folder / "summary.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Report:", path)
    print("S07.1 COMPLETE")
    return folder


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description="S07.1 | Rates within each controlled case only")
    parser.add_argument("--check", action="store_true", required=True, help="run S07.1 unit tests")
    parser.add_argument("--s05", help="S05 folder name under results/ao_sca_baseline")
    parser.add_argument("--s06", help="S06 folder name under results/ao_sca_baseline")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1600 cases on 40 layouts")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--timing", action="store_true", help="replay the 19 controlled searches only")
    timing.add_argument("--reuse-timing", metavar="S07_FOLDER",
                        help="reuse the timing file and input folders of a previous S07 run")
    args = parser.parse_args(argv)
    previous = None
    if args.reuse_timing:
        # Dung ten va pham vi goc tu summary.json, khong chon thu muc moi nhat.
        src = _folder(args.reuse_timing, "S07")
        previous = read_json(src / "summary.json")
        if previous.get("stage") != "S07" or not previous.get("controlled_timing"):
            parser.error("The S07 folder must include a completed timing benchmark")
        options = previous["options"]
        for name in ("s05", "s06"):
            if getattr(args, name) and getattr(args, name) != options[name]:
                parser.error(f"--{name} differs from the saved timing run")
            setattr(args, name, options[name])
        if not (args.controlled or args.sampled):
            args.controlled, args.sampled = options["controlled"], options["sampled"]
    if (args.timing or args.reuse_timing) and not args.controlled:
        parser.error("Timing needs --controlled")
    if args.s05 or args.s06 or args.controlled or args.sampled:
        if not (args.s05 and args.s06 and (args.controlled or args.sampled)):
            parser.error("Supply --s05 and --s06 and select --controlled and/or --sampled")
    return args, previous


def main():
    args, previous = _arguments()
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s07"))
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise SystemExit("S07.1 CHECK FAILED")
    print("S07.1 CHECK PASSED", flush=True)
    if args.s05:
        run(args, result.testsRun, previous)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as err:
        raise SystemExit(f"S07.1 STOPPED: {err}") from err
