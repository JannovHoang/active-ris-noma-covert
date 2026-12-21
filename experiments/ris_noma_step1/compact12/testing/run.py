"""Run the independent test, resume complete groups or verify saved results."""
import os
import sys
from argparse import ArgumentParser
from multiprocessing import freeze_support
from pathlib import Path


def main():
    cli = ArgumentParser(description='T13: independent test of the six fixed allocation methods')
    mode = cli.add_mutually_exclusive_group(required=True)
    # Check validates the plan. Prepare freezes the test layouts. Test performs search and
    # independent assessment. Verify reads saved records without generating new solutions.
    for verb, help_text in (
        ('check','Check T11, T12 and the test design. Do not create test data.'),
        ('prepare','Screen and freeze the 40 layouts only.'),
        ('test','Run the complete test or resume saved groups.'),
        ('verify','Check existing results without starting or repeating any simulation.')):
        mode.add_argument('--'+verb, action='store_const', dest='mode', const=verb, help=help_text)
    cli.add_argument('--workers', type=int, choices=range(1,9), default=min(os.cpu_count() or 1,4))
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    path = Path(__file__).resolve()
    step = path.parents[2]
    if path.parent != step/'compact12'/'testing':
        cli.error('Install compact12 in experiments/ris_noma_step1/')
    sys.path.insert(0,str(step))
    from compact12.testing.design import HERE, OUT
    from compact12.testing.pipeline import execute
    from compact12.train.run import single_writer
    if HERE != path.parent:
        raise RuntimeError('Unexpected Python package location')
    print('Python:',sys.executable,flush=True)
    # Only one terminal may write to the T13 output folder at a time.
    with single_writer(OUT):
        execute(args.mode,args.workers)


if __name__=='__main__':
    freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('T13 interrupted. Wait for workers to stop and rerun with --test to resume.')

