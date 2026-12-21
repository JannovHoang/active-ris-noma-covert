"""T11. Lựa chọn trên tập xác thực, có thể tiếp tục sau khi gián đoạn."""
import argparse
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='Active RIS NOMA v2, T11')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--select', action='store_true', help='Select models and PSO budget, or resume')
    mode.add_argument('--check', action='store_true', help='Check T10 weights and validation inputs only')
    mode.add_argument('--verify', action='store_true', help='Validate completed selection without repeating PSO')
    parser.add_argument('--workers', type=int, default=min(4,os.cpu_count() or 1), choices=range(1,9))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    path = Path(__file__).resolve()
    step = path.parents[2]
    if path.parent != step / 'physics_select' / 'v2':
        parser.error('Copy v2 into experiments/ris_noma_step1/physics_select/')
    sys.path.insert(0,str(step))
    from physics_train.v2.run import single_writer
    from physics_select.v2.inputs import HERE, OUT
    from physics_select.v2.pipeline import execute
    if path.parent != HERE:
        raise RuntimeError('Wrong physics_select package')
    print(f'Python: {sys.executable}', flush=True)
    with single_writer(OUT):
        execute('check' if args.check else 'verify' if args.verify else 'select',args.workers)


if __name__ == '__main__':
    freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('T11 interrupted. Wait for workers to stop, then use --select again.')
