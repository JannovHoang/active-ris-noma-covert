"""S08.1. Xuat duong hoi tu AO va PSO tu cac bao cao da hoan thanh."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

# Dung chung thu muc du an va thu muc ket qua voi S07.1.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ao_sca.convergence import CASES, METHODS, collect, _same
from ao_sca.plot_s08 import draw
from ao_sca.run_s05 import _write_csv
from ao_sca.run_s07 import BASE, _folder
from physics_update.runtime import digest
from physics_update.v2.scenario import P


def endpoints(raw):
    # Giu tung seed rieng de doi chieu vong kha thi dau tien va chi phi luc dung.
    runs = {}
    for p in raw:
        tag = tuple(p[k] for k in (*CASES[0], "method", "seed"))
        runs.setdefault(tag, []).append(p)
    result = []
    for points in runs.values():
        first = next((p for p in points if p["feasible"]), None)
        last = points[-1]
        identity = {key: last[key] for key in (*CASES[0], "method", "seed")}
        result.append(dict(**identity, first_feasible_round=first["round"] if first else None,
                           first_feasible_evaluations=first["evaluations"] if first else None,
                           last_round=last["round"], total_evaluations=last["evaluations"],
                           last_feasible=last["feasible"], final_rb_search=last["rb_search"]))
    return result


def display(curves):
    print("Search only | 10,000 samples | feasible AO and PSO gbest | bit/s/Hz")
    for case in CASES:
        print(f"Layout {case['layout_id']} K={case['k']} case={case['case_index']} "
              f"{case['power_dbm']:g} dBm xi={case['xi']:.2f}")
        for method in METHODS:
            rows = [r for r in curves if _same(r, case) and r["method"] == method]
            last = rows[-1]
            value = "-" if last["rb_search"] is None else f"{last['rb_search']:.9f}"
            counts = " -> ".join(f"{r['feasible_runs']}/{r['runs']}" for r in rows[:3])
            print(f"  {method}: last round {last['round']}, {last['evaluations']} evaluations/run,"
                  f" Rb={value}, initial feasible counts: {counts}")


def run(name, tests):
    # Doc S05 va S06 dung theo tham chieu S07.1. Khong tu chon bao cao moi nhat.
    raw, curves, details, sources = collect(_folder(name, "S07_1"), _folder)
    display(curves)
    files = {"traces.csv": raw, "curves.csv": curves, "endpoints.csv": endpoints(raw)}
    target = BASE / datetime.now(timezone.utc).strftime("S08_1_%Y%m%d_%H%M%S_%fZ")
    # Chi cong bo thu muc sau khi ghi du cac tep va ve hinh thanh cong.
    with TemporaryDirectory(dir=BASE, prefix=".tmp_S08_1_") as tmp:
        folder = Path(tmp)
        for filename, rows in files.items():
            _write_csv(folder / filename, rows)
        draw(folder, curves)
        names = ("run_s08.py", "convergence.py", "plot_s08.py", "tests/s08/test_convergence.py")
        report = dict(
            stage="S08", revision="S08.1", report_schema="S08.case_convergence.v1",
            tests_passed=tests, s07=name, inputs_sha256=sources,
            search_n=P["samples"]["search"], dep_margin=P["dep_search_margin"],
            source_sha256_lf={n: digest(HERE / n, text=True) for n in names},
            cases=details, row_counts={n: len(data) for n, data in files.items()},
            metrics=dict(
                rb_search="bit/s/Hz on search samples only. No selection using audit outcomes.",
                curves="One case, method and round per row. Mean of feasible PSO gbest scores."
                       " Empty rate if none. Sample SD requires at least two feasible seeds.",
                AO="Round 0 = S02. One point after SCA and Brent per completed AO round.",
                evaluations="Cumulative full S01 evaluations per run including initialization."
                            " Excludes auxiliary rate and derivative calls. Not runtime.",
                PSO="Separate runs with 30 particles per sweep. Round 1 is the initial swarm."),
            reports_sha256={p.name: digest(p) for p in sorted(folder.iterdir())})
        (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        folder.rename(target)
    print(f"Saved {len(raw)} trace rows and {len(curves)} curve points. No solver replay.")
    print("Figures:", target / "convergence.pdf")
    print("Report:", target / "summary.json")
    print("S08.1 COMPLETE")
    return target


def main():
    parser = argparse.ArgumentParser(description="S08.1 | Convergence within each controlled case")
    parser.add_argument("--check", required=True, action="store_true", help="run the S08.1 tests")
    parser.add_argument("--s07", help="S07_1 folder name under results/ao_sca_baseline")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s08"))
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun or result.skipped:
        raise SystemExit("S08.1 CHECK FAILED")
    print("S08.1 CHECK PASSED", flush=True)
    if args.s07:
        run(args.s07, result.testsRun)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as err:
        raise SystemExit(f"S08.1 STOPPED: {err}") from err
