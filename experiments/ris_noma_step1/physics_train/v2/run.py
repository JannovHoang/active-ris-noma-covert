"""T10. Huấn luyện GNN và MLP trên các nhãn đã chọn và lưu lịch sử từng epoch."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import freeze_support, get_context
import os
from pathlib import Path
import sys
from tempfile import gettempdir


@contextmanager
def single_writer(folder):
    from physics_update.graph import profile_signature
    # Khóa với tiến trình khác mở từ một cửa sổ VS Code thứ hai.
    name = 'ris_t10_' + profile_signature(str(folder).casefold())[:24] + '.lock'
    with (Path(gettempdir()) / name).open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                if not handle.tell():
                    handle.write(b'0')
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('T10 already active or temporary lock unavailable') from error
        yield


def main():
    cli = ArgumentParser(description='T10: GNN and MLP training from the T09 selection')
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', action='store_true', help='Train from scratch or resume saved runs')
    mode.add_argument('--check', action='store_true', help='Check input data without training')
    mode.add_argument('--verify', action='store_true', help='Recheck all saved weights and histories')
    cli.add_argument('--workers', type=int, choices=range(1, 7), default=min(3, os.cpu_count() or 1))
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    path = Path(__file__).resolve()
    step = path.parents[2]
    if path.parent != step / 'physics_train' / 'v2':
        cli.error('Copy v2 into experiments/ris_noma_step1/physics_train/')
    sys.path.insert(0, str(step))
    from physics_data.v2.labels.protocol import fixed
    from physics_data.v2.layouts import require
    from physics_data.v2.storage import encoded
    from physics_train.v2.dataset import HERE, OUT, FIG, RUNS, read_data, run_name
    from physics_train.v2.fit import cpu, train_run
    from physics_train.v2.report import check_fit, make_report
    from physics_train.v2.figure import make_figure
    require(HERE == path.parent, 'Unexpected training package')
    cpu()
    with single_writer(OUT):
        rt, plan, norm, rows = read_data()
        print(f'Archive OK ({len(rt.verified_files)} files). Python: {sys.executable}', flush=True)
        print('Normalization: 2048 training inputs. Loss uses selected labels only.', flush=True)
        for split, n in plan['counts'].items():
            print(f"{split}: selected={n['labeled']}/{n['inputs']}, missing={n['missing']}", flush=True)
        if args.check:
            print('T10 INPUTS OK')
            return
        fixed(OUT / 'plan', {'manifest.json': encoded(plan), 'normalizer.json': encoded(norm)}, args.verify)
        todo = []
        for kind, seed in RUNS:
            name = run_name(kind, seed)
            if (OUT / 'runs' / name).exists():
                check_fit(plan, kind, seed)
                print(f'T10 {name}: already saved', flush=True)
            else:
                todo.append((kind, seed))
        if todo:
            require(args.train and not (OUT / 'report').exists() and not FIG.exists(),
                    'A completed training run is missing. Preserve the output for inspection.')
            workers = min(args.workers, len(todo))
            print(f'T10: {len(todo)} runs pending, {workers} workers, 200 epochs per run', flush=True)
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
                # Không xếp chờ cả sáu lần chạy. Khi dừng, không mở thêm lượt mới.
                for offset in range(0, len(todo), workers):
                    tasks = [pool.submit(train_run, k, s, plan['sha256'])
                             for k, s in todo[offset:offset+workers]]
                    for task in as_completed(tasks):
                        task.result()
            require(read_data()[1] == plan, 'Training inputs or configuration changed')
        print('T10: reloading all 36 checkpoints and checking losses...', flush=True)
        info, curve = make_report(rt, plan, norm, rows, args.verify)
        make_figure(info, curve, args.verify)
        print(f"Training runs: {len(info['runs'])}, history rows: {info['history_rows']}, "
              f"checkpoints: {len(info['checkpoints'])}")
        print(OUT / 'report' / 'summary.json')
        print(FIG / 'H3_training_loss.png')
        print('T10 TRAINING VERIFIED' if args.verify else 'T10 TRAINING COMPLETE')


if __name__ == '__main__':
    freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('T10 interrupted. Wait for workers to stop, then rerun with --train.')
