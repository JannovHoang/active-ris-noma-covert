"""Run T10 through T14 using the training layouts and PSO labels frozen at T09."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# Read the original labels in place. Each new stage writes under ris_noma_12.
LABELS = ROOT / 'datasets' / 'ris_noma_v2' / 'labels'
JOBS = (
    ('T10', 'train', 'train'),
    ('T11', 'selection', 'select'),
    ('T12', 'selection/ablation', 'compare'),
    ('T13', 'testing', 'test'),
    ('T14', 'testing/plots', 'build'),
)


# Compare the T09 plan, selection index and both label files before and after each stage.
def label_hashes():
    frozen = LABELS / 'frozen'
    files = [LABELS/'plan'/'manifest.json', frozen/'index.json',
             frozen/'train.jsonl', frozen/'validation.jsonl']
    snapshot = {}
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f'Missing existing T09 file: {path}. Check the repository and local data.')
        with path.open('rb') as stream:
            snapshot[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return snapshot


def launch(job, mode, workers):
    stage, folder, _ = job
    # Use the same Python interpreter even if PowerShell did not activate the environment.
    cmd = [sys.executable, '-B', '-u', str(HERE/folder/'run.py'), '--'+mode]
    if stage != 'T14':
        cmd.extend(['--workers', str(workers)])
    print(f'\n=== 12-12-2 | {stage} --{mode} ===', flush=True)
    env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    # Stop on the first failed stage so later steps cannot consume partial results.
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description='Active RIS-NOMA 12-12-2 | T09 read only')
    choose = parser.add_mutually_exclusive_group(required=True)
    for name, help_text in [('check','Check T09, new input tensors and both networks'),
                            ('all','Check inputs, then run or resume T10 to T14'),
                            ('verify','Verify saved T10 through T13 and inputs to T14')]:
        choose.add_argument('--'+name, dest='action', action='store_const', const=name, help=help_text)
    for stage, _, name in JOBS:
        choose.add_argument('--'+name, dest='action', action='store_const', const=name, help=stage+' only')
    parser.add_argument('--workers', type=int, choices=range(1,7), default=4)
    args = parser.parse_args()
    if sys.version_info < (3,11):
        parser.error('Use the existing project interpreter (Python 3.12 recommended).')
    if HERE != ROOT/'experiments'/'ris_noma_step1'/'compact12':
        parser.error('Copy compact12 directly into experiments/ris_noma_step1 without nesting it twice.')
    step = HERE.parent
    for f in ('physics_update/v2/config.json', 'physics_data/v2/labels/protocol.py',
              'physics_train/io.py','physics_update/models.py'):
        if not (step/f).is_file():
            parser.error('Missing v2 dependency: '+str(step/f))
    # Refuse redirected output folders to avoid overwriting the v2 baseline.
    for area in ('results','figures'):
        out=ROOT/area/'ris_noma_12'
        if out.resolve()!=out:
            parser.error('Output path redirected: '+str(out))
    print('Python:',sys.executable,flush=True)
    print('T09 (read only):',LABELS/'frozen',flush=True)
    print('New results:',ROOT/'results'/'ris_noma_12',flush=True)
    before = label_hashes()
    queue=[]
    # The check builds input tensors and tests both networks before any optimizer step.
    if args.action in ('check','all'):
        queue.append((JOBS[0],'check'))
    for job in JOBS:
        # T14 reads the saved test report. Its check
        # validates inputs without rendering a new report.
        if args.action=='verify':
            queue.append((job,'check' if job[0]=='T14' else 'verify'))
        elif args.action in ('all',job[2]):
            queue.append((job,job[2]))
    for job,mode in queue:
        try:
            launch(job, mode, args.workers)
        finally:
            # Run even if a subprocess fails. This checks the
            # files against their contents at launch.
            if label_hashes() != before:
                raise RuntimeError('T09 files changed during execution. Inspect before continuing.')
        print('T09 UNCHANGED (SHA-256)',flush=True)
    if args.action=='all':
        print('12-12-2 COMPLETE | T10-T14',flush=True)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Wait for workers to stop and rerun the same command.')
    except subprocess.CalledProcessError as exc:
        sys.exit(f'Stopped at {exc.cmd[4]} (exit {exc.returncode}). See the error above.')
    except (OSError,RuntimeError) as exc:
        sys.exit('STOP: '+str(exc))
