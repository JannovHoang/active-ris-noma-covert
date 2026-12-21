"""Điều phối theo nhóm. Chỉ tiến trình chính được ghi kết quả."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from multiprocessing import get_context
from tempfile import gettempdir
from pathlib import Path
from time import monotonic

from physics_update.graph import profile_signature
from ..layouts import require
from .checks import validate_block
from .compute import ROLES, group_result, runtime
from .protocol import (DATA, RESULTS, check_stage_files, make_seal, parent_group, preflight,
                       read_group, register, save_block)


@contextmanager
def single_writer():
    # Hệ điều hành tự nhả khóa nếu tiến trình bị dừng, kể cả khi mất điện.
    import os
    lock = Path(gettempdir()) / ('ris_t09_' + profile_signature(str(DATA).casefold())[:24] + '.lock')
    with lock.open('a+b') as fh:
        try:
            if os.name == 'nt':
                import msvcrt
                if not fh.tell():
                    fh.write(b'0')
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('T09 is already running or the temporary lock is unavailable') from error
        yield


def compute_one(role, job, parent_hash):
    """Không truyền mẫu fading giữa các tiến trình, chỉ truyền thông tin bố trí."""
    prior = None
    if role != 'search':
        prior = read_group(ROLES[ROLES.index(role)-1], job, parent_hash)
    block = group_result(role, job, prior)
    validate_block(runtime(), role, job, block, prior)
    return block


def calculate(role, todo, previous, workers):
    # Hạn chế số việc đã giao, không giữ tất cả lịch sử PSO trong RAM.
    it = iter(todo)
    pending = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        def submit():
            job = next(it, None)
            if job is not None:
                key = previous['groups'][job['group']] if previous else None
                pending[pool.submit(compute_one, role, job, key)] = job
        for _ in range(workers):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    block = future.result()
                except Exception as exc:
                    raise RuntimeError(f"Technical failure in {role}/{job['group']}. No physical failure recorded.") from exc
                submit()
                yield job, block


def do_stage(rt, role, plan, jobs, previous, workers, read_only):
    existing, locked = check_stage_files(role, jobs, previous, plan)
    todo, hashes = [], {}
    total = len(jobs)
    print(f"T09 {role}: checking {len(existing)}/{total} saved groups", flush=True)
    for job in jobs:
        key = job['group']
        if key not in existing:
            todo.append(job)
            continue
        block = read_group(role, job, locked['groups'][key] if locked else None)
        require(block['plan_sha256'] == plan['sha256'] and
                block['previous_sha256'] == (previous['sha256'] if previous else None),
                f'Incompatible saved group: {role}/{key}')
        validate_block(rt, role, job, block, parent_group(role, job, previous))
        hashes[key] = block['sha256']
    if read_only and (todo or not locked):
        raise ValueError(f'Incomplete {role}. Use --generate to resume.')
    if todo:
        start = monotonic()
        for finished, (job, data) in enumerate(calculate(role, todo, previous, workers), 1):
            save_block(role, job, data, plan, previous)
            block = read_group(role, job)
            hashes[job['group']] = block['sha256']
            n = len(hashes)
            if finished == 1 or n % 8 == 0 or n == total:
                eta = (monotonic()-start) * (total-n) / finished / 60
                estimate = f', stage ETA ~{eta:.1f} min' if finished >= workers and n < total else ''
                print(f'T09 {role}: {n}/{total} groups saved{estimate}', flush=True)
    require(len(hashes) == total, f'Incomplete {role} stage')
    seal = make_seal(plan, role, jobs, hashes, previous, read_only)
    print(f'T09 {role}: {total}/{total} groups locked', flush=True)
    return seal


def execute(rt, mode, workers):
    from .report import finish
    plan, jobs = preflight(rt)
    print('T07/T08 OK. 2048 train + 512 validation. PSO seed 101, 30 x 60 per case.')
    print('Search: DEP target + 0.01, QoS 0.20. Selection and audit: original targets.', flush=True)
    if mode == 'check':
        print('T09 INPUT CHECK PASSED - read only')
        return
    read_only = mode == 'verify'
    register(plan, read_only)
    seals, previous = {}, None
    for role in ROLES:
        previous = do_stage(rt, role, plan, jobs, previous, workers, read_only)
        seals[role] = previous
    require(preflight(rt)[0] == plan, 'T09 inputs changed while running')
    finish(plan, jobs, seals, read_only)
    print(DATA / 'frozen')
    print(RESULTS / 'summary.json')
    print('T09 LABELS VERIFIED' if read_only else 'T09 LABELS COMPLETE')
