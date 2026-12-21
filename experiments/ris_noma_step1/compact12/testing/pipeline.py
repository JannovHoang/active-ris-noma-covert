"""Save results by group and freeze all proposed solutions before independent testing."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from physics_data.v2.labels.protocol import fixed,compact
from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded,signed,verified
from physics_update.v2.scenario import PROFILE
from .checks import check_block
from .design import OUT, NUMBER, identities, preflight, obtain_layouts, make_jobs
from .experiment import compute, init_worker, load_group


def calculate(stage,jobs,workers,plan,graph,parents):
    # Bound the queue so an interruption leaves only the active groups in progress.
    pending, todo = {},iter(jobs)
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn'),
            initializer=init_worker,initargs=(stage,plan,graph if stage=='search' else None)) as pool:
        def add_one():
            job=next(todo,None)
            if job:
                previous=parents.get(job['group'])
                future=pool.submit(compute,stage,job,previous,workers)
                pending[future]=job
        for _ in range(workers):
            add_one()
        while pending:
            for task in wait(pending,return_when=FIRST_COMPLETED)[0]:
                job=pending.pop(task)
                try:
                    data,blob=task.result()
                except Exception as exc:
                    raise RuntimeError(f"T13 {stage}/{job['group']} failed. "
                                       "This is a technical error, not a failed allocation.") from exc
                add_one()
                yield job,data,blob


def save_group(folder,result,blob):
    require(not folder.exists() and folder.resolve()==folder,'Unexpected group output')
    folder.parent.mkdir(parents=True,exist_ok=True)
    # Write the full group in a temporary directory, then publish it with one rename.
    with TemporaryDirectory(prefix='.writing_',dir=folder.parent) as temp:
        step=Path(temp)/'ready'
        step.mkdir()
        (step/'result.json').write_text(compact(result),encoding='utf-8',newline='\n')
        if blob is not None:
            (step/'willie.npz').write_bytes(blob)
        step.rename(folder)


def stage_run(stage,jobs,plan,graph,prior,workers,read_only):
    root=OUT/stage
    expected={j['group'] for j in jobs}
    require(len(expected)==len(jobs) and root.resolve()==root,'Repeated or redirected group')
    parents=prior['groups'] if prior else {}
    lock=root/'lock'
    if root.exists():
        require(all(p.name in expected or p.name=='lock' or p.name.startswith('.writing_')
                    for p in root.iterdir()), f'Unexpected file in {root}')
    # Reuse saved groups only when their plan and expected identities match the current run.
    if lock.exists():
        known=verified(lock/'index.json')
        require(set(known['groups'])==expected and known['plan']==plan['sha256'],
                'Lock belongs to a different test')
    else:
        known=None
    saved,missing={},[]
    def validate(job,result,blob):
        group=job['group']
        parent=load_group('search',job,parents[group]) if prior else None
        check_block(stage,job,result,plan,parent,blob)
        saved[group]=result['sha256']
    print(f'T13 {stage}: checking {len(jobs)} groups',flush=True)
    for job in jobs:
        group=job['group']
        if (root/group).exists():
            block=load_group(stage,job,known['groups'][group] if known else None)
            p=root/group/'willie.npz'
            validate(job,block,p.read_bytes() if p.exists() else None)
        else:
            missing.append(job)
    if missing:
        require(not read_only and not known and not (OUT/'report').exists()
                and (stage!='search' or not (OUT/'audit').exists()),
                f'Incomplete or changed {stage}. A read-only check never starts new calculations.')
        start=monotonic()
        total=len(jobs)
        todo=sum(len(j['points']) for j in missing)
        done=0
        print(f'T13 {stage}: {len(saved)}/{total} saved. Running with {workers} workers.',flush=True)
        for job,result,blob in calculate(stage,missing,workers,plan,graph,parents):
            # Convert tuples to the lists that JSON readers will see on a later restart.
            result=json.loads(compact(result))
            validate(job,result,blob)
            save_group(root/job['group'],result,blob)
            done+=len(job['points'])
            if done==len(job['points']) or len(saved)%4==0 or len(saved)==total:
                # Estimate the remaining time using completed cases because the first groups
                # also contain controlled points and can be larger than the other groups.
                eta=(monotonic()-start)*(todo-done)/done/60
                remaining=f', stage ETA ~{eta:.1f} min' if done<todo and done>=32 else ''
                print(f'T13 {stage}: {len(saved)}/{total} groups saved{remaining}',flush=True)
    require(identities()==plan['sources'] and set(saved)==expected,'Code changed or missing groups')
    # Read the saved files back before locking a stage for the first time.
    if not known:
        for job in jobs:
            load_group(stage,job,saved[job['group']])
    seal=signed(dict(profile=PROFILE,stage=stage,plan=plan['sha256'],
                     previous=prior['sha256'] if prior else None,groups=dict(sorted(saved.items()))))
    fixed(lock,{'index.json':encoded(seal)},read_only)
    print(f'T13 {stage}: {len(saved)}/{len(jobs)} groups locked',flush=True)
    return seal


def execute(mode,workers):
    rt,plan,graph=preflight()
    print(f"Archive OK ({len(rt.verified_files)} files). T11 and T12 match.")
    for name,m in plan['models'].items():
        print(f"{name.upper()}: seed {m['seed']}, epoch {m['epoch']}, delta {m['delta']}")
    print("Test layout IDs from", plan['settings']['splits']['test']['first'],
          "| Short PSO evaluations:", plan['budgets']['short'], flush=True)
    n=plan['sample_sizes']
    print(f"Controlled: {n['controlled']} cases. Sampled: {n['sampled']}. "
          f"Total: {sum(n.values())*14} assessments. No fitting or reselection.",flush=True)
    if mode=='check':
        print('T13 INPUT CHECK PASSED')
        return
    read_only=mode=='verify'
    if OUT.exists() and not (OUT/'protocol').exists():
        require(not any(not x.name.startswith('.writing_') for x in OUT.iterdir()),
                'Existing output without a T13 protocol')
    fixed(OUT/'protocol',{'manifest.json':encoded(plan)},read_only)
    design,records=obtain_layouts(rt,plan,read_only)
    jobs=make_jobs(plan,design,records)
    print(f"T13: {NUMBER} accepted layouts. Controlled layout {records[0]['layout_id']}. "
          f"{len(jobs)} groups per stage.",flush=True)
    if mode=='prepare':
        print('T13 LAYOUTS READY')
        return
    # Complete the search for every layout and K before simulating the independent audit.
    # The audit receives the saved solutions and cannot change the proposed allocations.
    first=stage_run('search',jobs,plan,graph,None,workers,read_only)
    second=stage_run('audit',jobs,plan,None,first,workers,read_only)
    from .report import finish
    finish(plan,design,jobs,first,second,read_only)
    print('T13 TEST VERIFIED' if read_only else 'T13 TEST COMPLETE')

