"""Resume validation by group and let the parent process publish completed results."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from time import monotonic

from physics_data.v2.labels.protocol import compact, fixed
from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded, signed, verified
from physics_update.v2.scenario import PROFILE
from physics_update.runtime import digest
from .checks import check_group
from .choices import pick_models
from .inputs import HERE, OUT, SEEDS, freeze, prepare
from .physics import (budget_jobs, compute, get_result, scoring_jobs, seed_job)


def identify(job):
    return job.get('key', job['group'])


def calculate(stage, todo, workers):
    queue = iter(todo)
    pending = {}
    # Keep at most one active group per worker and submit a replacement as each group finishes.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        def add_one():
            job = next(queue, None)
            if job is not None:
                pending[pool.submit(compute, stage, job)] = job
        for _ in range(workers):
            add_one()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                job = pending.pop(task)
                try:
                    result = task.result()
                except Exception as error:
                    raise RuntimeError(f"Calculation failed: {stage}/{identify(job)}. "
                                       "This is not counted as a physical failure.") from error
                add_one()
                yield job, result


def run_stage(rt, stage, jobs, plan, parent, workers, read_only):
    folder = OUT / stage
    idx = folder / 'lock' / 'index.json'
    total = len(jobs)
    keys = [identify(j) for j in jobs]
    require(len(set(keys)) == total and folder.resolve() == folder, 'Invalid output or repeated group')
    if folder.exists():
        require(all(p.name in keys or p == idx.parent or p.name.startswith('.writing_')
                    for p in folder.iterdir()), f'Unexpected files in {folder}')
    # A completed group set belongs to one specific plan and one upstream selection.
    old = verified(idx) if idx.exists() else None
    if old is not None:
        require(old['plan_sha256'] == plan['sha256'] and old['parent'] == parent and
                old['stage'] == stage and list(old['groups']) == keys, 'Mismatched frozen stage')
    if read_only and not old:
        raise FileNotFoundError(idx)
    todo, hashes = [], {}
    print(f'T11 {stage}: checking {total} groups', flush=True)
    # Validate saved groups before queuing the remaining work after an interruption.
    for job in jobs:
        name = identify(job)
        path = folder / name
        if not path.exists():
            require(not old, f'Group missing after freeze: {path}')
            todo.append(job)
            continue
        data = get_result(stage, name, old['groups'][name] if old else None)
        check_group(rt, stage, job, data)
        hashes[name] = data['sha256']
    if todo:
        initial = len(hashes)
        workers = min(workers, len(todo))
        print(f'T11 {stage}: {initial}/{total} saved. Running with {workers} workers.', flush=True)
        t = monotonic()
        for job, data in calculate(stage, todo, workers):
            name = identify(job)
            check_group(rt, stage, job, data)
            fixed(folder / name, {'result.json':compact(data)})
            get_result(stage, name, data['sha256'])
            hashes[name] = data['sha256']
            n = len(hashes)
            if n == initial+1 or n % 4 == 0 or n == total:
                done = n-initial
                # Estimate remaining minutes for this stage from
                # groups completed since this invocation.
                eta = (monotonic()-t)*(total-n)/(done*60.)
                suffix = f', stage ETA ~{eta:.1f} min' if done >= workers and n < total else ''
                print(f'T11 {stage}: {n}/{total} groups saved{suffix}', flush=True)
    # Bind each saved result to its group ID so downstream stages can detect mixed runs.
    result = signed(dict(profile=PROFILE, stage=stage, plan_sha256=plan['sha256'], parent=parent,
                         groups={key:hashes[key] for key in keys}))
    fixed(folder / 'lock', {'index.json':encoded(result)}, read_only)
    print(f'T11 {stage}: {total}/{total} groups locked', flush=True)
    return result


def code_identity():
    files = ('__init__.py','inputs.py','physics.py','checks.py','choices.py',
             'pipeline.py','report.py','figure.py','run.py')
    return {f:digest(HERE/f, text=True) for f in files}


def execute(mode, workers):
    from .report import finish
    read_only = mode == 'verify'
    code = code_identity()
    rt, plan, jobs = prepare()
    print(f"Archive OK ({len(rt.verified_files)} files). T10 OK: 36 checkpoints.")
    print(f"Validation: 512 inputs, including {plan['n_unlabeled']} without a label.")
    print('Models: 108 configurations x 512 inputs = 55296 physical assessments.')
    print(f"Budget layouts: {plan['budget_layout_ids']}. PSO seeds: {list(SEEDS)}.", flush=True)
    # The check stops after building candidate predictions, before the costly fading simulation.
    if mode == 'check':
        print('T11 INPUT CHECK PASSED')
        return
    require(not (OUT/'report').exists() or (OUT/'budget'/'lock'/'index.json').is_file(),
            'A previously completed selection is missing frozen stage data')
    freeze(plan, jobs, read_only)
    fixed(OUT / 'protocol', {'sources.json':encoded(code)}, read_only)
    # First score direct network outputs on the complete validation set and lock both winners.
    ms = run_stage(rt, 'model', jobs, plan, plan['sha256'], workers, read_only)
    models = pick_models(plan, ms, read_only)
    subset = budget_jobs(jobs, plan, models)
    # Then run three PSO seeds for each of 16 layout and K combinations.
    search = [seed_job(j, s) for j in subset for s in SEEDS]
    ss = run_stage(rt, 'search', search, plan, models['sha256'], workers, read_only)
    # Assess the saved search outputs on independent fading before choosing a budget.
    bs = run_stage(rt, 'budget', scoring_jobs(subset,ss), plan, ss['sha256'], workers, read_only)
    require(code_identity() == code, 'Selection source changed during execution')
    require(prepare()[1] == plan, 'Training inputs or model predictions changed')
    finish(plan, models, ss, bs, read_only)
    print(OUT / 'report' / 'summary.json')
    print('T11 SELECTION VERIFIED' if read_only else 'T11 SELECTION COMPLETE')
