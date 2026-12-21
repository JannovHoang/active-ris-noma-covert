"""Tạo và kiểm định nhãn. Thực thi từ Terminal của VS Code."""
import argparse
import os
from pathlib import Path
import sys


def main():
    cli = argparse.ArgumentParser(description='Active RIS NOMA v2, T09')
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument('--generate', action='store_true', help='generate labels or resume a partial run')
    action.add_argument('--check', action='store_true', help='inspect T07/T08 and the PSO plan without writing')
    action.add_argument('--verify', action='store_true', help='validate all finished T09 data without running PSO')
    cli.add_argument('--workers', type=int, choices=range(1,9), default=min(4, os.cpu_count() or 1))
    options = cli.parse_args()
    sys.dont_write_bytecode = True
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    path = Path(__file__).resolve()
    step = path.parents[3]
    if path.parent != step / 'physics_data' / 'v2' / 'labels':
        cli.error('Copy labels into experiments/ris_noma_step1/physics_data/v2/')
    sys.path.insert(0, str(step))
    from physics_data.v2.labels.compute import HERE, runtime
    from physics_data.v2.labels.pipeline import execute, single_writer
    if HERE != path.parent:
        raise RuntimeError('Another project is on the Python path')
    rt = runtime()
    print(f'Archive OK ({len(rt.verified_files)} files). Python: {sys.executable}', flush=True)
    if options.generate:
        with single_writer():
            execute(rt, 'generate', options.workers)
    else:
        execute(rt, 'verify' if options.verify else 'check', options.workers)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped. Run the same command again to keep the completed groups.')
        sys.exit(130)
