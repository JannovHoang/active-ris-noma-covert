"""Chạy riêng bước sinh bố trí hoặc đối chiếu biên trước khi tạo nhãn."""
import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='Active RIS NOMA v2: prepare development data')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true', help='T07: freeze training and validation cases')
    mode.add_argument('--probe', action='store_true', help='T08: rerun 1344 separate PSO margin trials')
    parser.add_argument('--workers', type=int, default=min(4, os.cpu_count() or 1), choices=range(1, 9))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    for name in ('OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    path = Path(__file__).resolve()
    root = path.parents[2]
    if path.parent != root / 'physics_data' / 'v2':
        parser.error('Copy this v2 folder into experiments/ris_noma_step1/physics_data/')
    sys.path.insert(0, str(root))
    from physics_update.v2.scenario import open_runtime, HERE as core
    from physics_data.v2.storage import HERE
    if core != root / 'physics_update' / 'v2' or HERE != path.parent:
        raise RuntimeError('Unexpected Python package location')
    rt = open_runtime(path.parents[4])
    print(f'Archive OK ({len(rt.verified_files)} files). Python: {sys.executable}', flush=True)
    if args.prepare:
        from physics_data.v2.layouts import prepare
        prepare(rt, args.workers)
    else:
        from physics_data.v2.probe import replay
        replay(rt, args.workers)


if __name__ == '__main__':
    main()
