"""S06. Chay PSO tu dau voi can Chuong 3 va luu tien do theo bo tri, K."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from multiprocessing import freeze_support, get_context
from pathlib import Path
import platform
import re
import sys
from time import perf_counter
import unittest

# Giu cach chay truc tiep tu PowerShell nhu S01-S05.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

import numpy as np
import scipy

from ao_sca.bounds import CONFIG
from ao_sca.pso_baseline import SWARM, SWEEPS, fingerprint, init_worker, run_group
from ao_sca.report_s06 import report
from ao_sca.run_s02 import _jobs
from compact12.testing.design import SEEDS
from physics_update.runtime import digest, read_json
from physics_update.v2.scenario import P, open_runtime

OUTPUT = ROOT / "results" / "ao_sca_baseline"


def _write(path, data):
    # File hoan chinh chi xuat hien sau khi ghi thanh cong.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description="S06 | PSO 5 and 60 with Chapter 3 bounds")
    parser.add_argument("--check", action="store_true", required=True, help="run S06 tests")
    parser.add_argument("--controlled", action="store_true", help="19 controlled cases")
    parser.add_argument("--sampled", action="store_true", help="1,600 sampled cases")
    parser.add_argument("--audit", action="store_true", help="audit all final allocations")
    parser.add_argument("--workers", type=int, choices=range(1, 9), help="process count, default 1")
    parser.add_argument("--resume", metavar="S06_FOLDER", help="resume using a previous S06 folder name")
    args = parser.parse_args(argv)
    if OUTPUT.resolve() != OUTPUT:
        parser.error("Unexpected results directory redirection")
    if args.resume:
        # Chi doc ten thu muc S06 ben trong results cua dung du an nay.
        if not re.fullmatch(r"S06_[0-9]{8}_[0-9]{6}_[0-9]{6}Z", args.resume):
            parser.error("Pass only the S06 folder name printed at startup")
        path = OUTPUT / args.resume / "plan.json"
        if path.resolve() != path or not path.is_file():
            parser.error("No matching S06 plan")
        plan = read_json(path)
        # Khong tu y doi pham vi thu nghiem hay so tien trinh khi chay tiep.
        for name in ("controlled", "sampled", "audit", "workers"):
            old = plan["options"][name]
            if getattr(args, name) and getattr(args, name) != old:
                parser.error(f"Resume cannot change --{name}")
            setattr(args, name, old)
    args.workers = args.workers or 1
    if args.audit and not (args.controlled or args.sampled):
        parser.error("--audit needs --controlled or --sampled")
    return args


def _plan(args, rt):
    # Doi chieu ca phan giai ma hat, bo danh gia S01 va thuat toan PSO goc.
    local = ("bounds.py", "evaluator.py", "run_s02.py", "pso_baseline.py",
             "report_s06.py", "run_s06.py", "tests/s06/test_pso_baseline.py")
    shared = ("physics_update/allocations.py", "physics_update/v2/search.py",
              "physics_update/v2/radio.py", "physics_update/v2/scenario.py",
              "physics_update/v2/evaluator.py", "compact12/testing/design.py")
    files = [HERE / n for n in local] + [HERE.parent / n for n in shared]
    files.append(Path(rt.module("pso").__file__))
    options = {n: getattr(args, n) for n in ("controlled", "sampled", "audit", "workers")}
    parts = {name: n for name, n in (("controlled", 19), ("sampled", 1600)) if options[name]}
    return dict(stage="S06", scope="random_pso_chapter3", s01=CONFIG, pso=P["pso"],
                options=options, parts=parts, seeds=SEEDS, sweeps=SWEEPS,
                budgets={m: SWARM*n for m, n in SWEEPS.items()},
                search_n=P["samples"]["search"], test_n=P["samples"]["test"] if args.audit else 0,
                dep_margin=P["dep_search_margin"], qos_margin=P["qos_search_margin"],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                source_sha256_lf={p.relative_to(ROOT).as_posix(): digest(p, text=True) for p in files})


def _phase(pool, tasks, label):
    # Chi dua nhom da ghi xong vao so dem. Neu bi ngat, giu cac nhom da hoan tat.
    start = perf_counter()
    reused = 0
    futures = [pool.submit(run_group, task) for task in tasks]
    try:
        for i, future in enumerate(as_completed(futures), 1):
            reused += int(future.result())
            if i == 1 or i % 5 == 0 or i == len(tasks):
                print(f"{label}: {i}/{len(tasks)} groups, reused {reused},"
                      f" elapsed {perf_counter()-start:.1f}s", flush=True)
    finally:
        for future in futures:
            future.cancel()
    return reused


def run_cases(rt, folder, plan):
    options = plan["options"]
    jobs, layouts = _jobs(rt, options["controlled"], options["sampled"])
    # Moi nhom co cung ma bo tri va K. Luu chu ky cua ca cau hinh va du lieu dau vao.
    tasks = []
    signature = fingerprint(plan)
    for i, job in enumerate(jobs):
        key = fingerprint([signature, job])
        tasks.append((job, folder / f"group_{i:03d}.json.gz", key, folder / f"audit_{i:03d}.json.gz"))
    n = sum(plan["parts"].values())
    print(f"S06: {n} cases, {n*len(SEEDS)*len(SWEEPS)} trials,"
          f" {n*len(SEEDS)*sum(plan['budgets'].values()):,} search evaluations", flush=True)

    # Dung tien trinh rieng de cac vong lap PSO co the chay song song tren Windows.
    with ProcessPoolExecutor(max_workers=options["workers"], mp_context=get_context("spawn"),
                             initializer=init_worker) as pool:
        search = [(job, path, key, None) for job, path, key, _ in tasks]
        reused = dict(search=_phase(pool, search, "PSO search"))
        # Khong mo mau kiem dinh truoc khi tat ca nhom tim kiem da hoan tat.
        if options["audit"]:
            reused["audit"] = _phase(pool, tasks, "Independent audit")

    outputs = report(folder, tasks, options["audit"], plan["parts"])
    return dict(layouts=layouts, groups=len(tasks), reused_groups=reused, **outputs)


def _checkpoint_plan(folder, plan):
    """Cho phep xuat lai bang QoS cua ban S06 dau khi ma tinh toan khong doi."""
    saved = read_json(folder / "plan.json")
    if saved == plan:
        return saved
    # Chi chap nhan dung bo ba tep bao cao, lenh chay va kiem thu da phat hanh.
    old = dict(plan["source_sha256_lf"])
    for name, sha in (
        ("report_s06.py", "d7c8628173660314e352585a4e74eef55a6be16ca6e673b21991522b5dab8956"),
        ("run_s06.py", "7806f4180646b6d53dd3254f213aa32cfc2a24d31e2bf5dd399f56a15941d022"),
        ("tests/s06/test_pso_baseline.py", "ed3be05d28b5a1bb08f650a14f4ba9b7302fc82630b1dcc1977496303a4dd12a"),
    ):
        old[(HERE / name).relative_to(ROOT).as_posix()] = sha
    if saved != dict(plan, source_sha256_lf=old):
        raise SystemExit("Code or settings differ from this S06 run. Start a new run.")
    print("Using original S06 checkpoints with the corrected QoS report.", flush=True)
    return saved


def main():
    args = _arguments()
    if HERE != ROOT / "experiments" / "ris_noma_step1" / "ao_sca":
        raise SystemExit("Expected experiments/ris_noma_step1/ao_sca under the project root")
    rt = open_runtime(ROOT)
    plan = _plan(args, rt)
    checkpoint_plan = plan
    if args.resume:
        folder = OUTPUT / args.resume
        checkpoint_plan = _checkpoint_plan(folder, plan)

    # Chay kiem thu truoc khi tao bao cao hoac tiep tuc mot lan chay cu.
    suite = unittest.defaultTestLoader.discover(str(HERE / "tests" / "s06"))
    tests = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if not tests.wasSuccessful() or not tests.testsRun or tests.skipped:
        raise SystemExit("S06 CHECK FAILED")
    print("S06 CHECK PASSED", flush=True)
    if not args.resume:
        folder = OUTPUT / datetime.now(timezone.utc).strftime("S06_%Y%m%d_%H%M%S_%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        _write(folder / "plan.json", plan)
    print("Folder:", folder, flush=True)
    result = dict(plan, tests_passed=tests.testsRun, report_schema="S06.2",
                  checkpoint_plan_sha256=fingerprint(checkpoint_plan))
    if plan["parts"]:
        print("Resume: python -B experiments/ris_noma_step1/ao_sca/run_s06.py"
              f" --check --resume {folder.name}", flush=True)
        result.update(run_cases(rt, folder, checkpoint_plan))

    _write(folder / "summary.json", result)
    print("Report:", folder / "summary.json")
    print("S06 COMPLETE")


if __name__ == "__main__":
    freeze_support()
    main()
