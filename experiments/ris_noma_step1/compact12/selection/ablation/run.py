"""Compare the selected GNN with messages enabled and muted in both layers."""
import argparse
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description='T12: GNN message ablation on the validation set')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--compare', action='store_true', help='Run or resume the paired comparison')
    mode.add_argument('--check', action='store_true', help='Inspect the network without channel simulation')
    mode.add_argument('--verify', action='store_true', help='Validate saved results without writing')
    parser.add_argument('--workers',type=int,choices=range(1,9),default=min(4,os.cpu_count() or 1))
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    path = Path(__file__).resolve()
    step = path.parents[3]
    if path.parent != step/'compact12'/'selection'/'ablation':
        parser.error('Copy the ablation folder into experiments/ris_noma_step1/compact12/selection/')
    sys.path.insert(0,str(step))
    from compact12.selection.ablation.experiment import HERE, OUT, prepare, compare
    from compact12.selection.ablation.report import display_inputs, finish
    from compact12.train.run import single_writer
    if HERE != path.parent:
        raise RuntimeError('Unexpected package directory')
    print(f'Python: {sys.executable}',flush=True)
    with single_writer(OUT):
        # Prepare both sets of predictions from the same frozen weights and validation graphs.
        meta, jobs = prepare()
        display_inputs(meta, jobs)
        if args.check:
            print('T12 NETWORK CHECK PASSED')
            return
        # Score the two predictions on the same fading samples or verify previously saved scores.
        blocks = compare(meta,jobs,args.workers,args.verify)
        finish(meta,jobs,blocks,args.verify)
        print('T12 ABLATION VERIFIED' if args.verify else 'T12 ABLATION COMPLETE')


if __name__ == '__main__':
    freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('T12 interrupted. Wait for workers to stop, then resume with --compare.')
