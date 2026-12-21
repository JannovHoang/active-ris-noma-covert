"""Kiểm tra hoặc thử nhỏ mô hình v2, không ghi vào thí nghiệm cũ."""
import argparse
import sys
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Active RIS NOMA v2: isolated checks")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="read-only physics and network tests")
    mode.add_argument("--pilot", action="store_true", help="isolated miniature run, never an official split")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    for name in ("OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    path = Path(__file__).resolve()
    sys.path.insert(0, str(path.parents[2]))
    from physics_update.v2.scenario import open_runtime, HERE
    if HERE != path.parent:
        raise RuntimeError("Interpreter imported another v2 directory")
    rt = open_runtime(path.parents[4])
    print(f"Archive OK ({len(rt.verified_files)} files). Python: {sys.executable}", flush=True)
    if args.check:
        from physics_update.v2.checks import run_checks
        run_checks(rt)
        print("T05 CHECK PASSED")
    else:
        from physics_update.v2.pilot import pilot, save_pilot
        report = pilot(rt)
        for folder in save_pilot(rt, report):
            print(folder)
        print("T06 PILOT PASSED - diagnostics only")


if __name__ == "__main__":
    main()
