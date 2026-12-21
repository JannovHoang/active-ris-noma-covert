"""Replay T11 validation cases in pairs with and without GNN messages."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

from physics_data.v2.labels.protocol import compact, fixed
from physics_data.v2.layouts import COUNTS, require
from physics_data.v2.storage import encoded, signed, verified
from physics_update.runtime import read_json, digest
from physics_update.v2.evaluator import Evaluator
from physics_update.v2.radio import calibrated
from physics_update.v2.scenario import PROFILE, P, fading, layout_for
from ..inputs import OUT as SELECTION, training_inputs, variant
from ..physics import get_result, runtime
from ..report import load_selection

HERE = Path(__file__).resolve().parent
OUT = SELECTION.parent / 'ablation'


def prepare():
    from ..pipeline import code_identity
    from .network import measure
    require(OUT.resolve() == OUT and SELECTION.resolve() == SELECTION, 'Unexpected output path')
    require(read_json(SELECTION/'protocol'/'sources.json') == code_identity(), 'Changed T11 source')
    rt, t10, norm, training, rows, layouts = training_inputs()
    t11, saved_norm, nets = load_selection(rt)
    plan = verified(SELECTION/'proposals'/'manifest.json')
    models = verified(SELECTION/'models'/'index.json')
    seal = verified(SELECTION/'model'/'lock'/'index.json')
    selected = t11['selected']['gnn']
    ref, delta, vid = selected['checkpoint'], selected['delta'], selected['id']
    # Delta zero identifies the uncalibrated T11 predictions of the same checkpoint.
    raw_id = variant(ref, 0)
    require(norm == saved_norm and t10['sha256'] == t11['training_sha256'] and
            training['sha256'] == t11['training_report_sha256'] and plan['config'] == P and
            plan['split'] == 'validation' and not plan['test_used'] and delta in P['deltas'] and
            seal['sha256'] == models['model_results_sha256'] and seal['stage'] == 'model' and
            seal['plan_sha256'] == plan['sha256'] == models['plan_sha256'] and
            models['chosen']['gnn']['id'] == vid == variant(ref,delta) and
            plan['variants'][vid] == dict(ref, id=vid, delta=delta),
            'The GNN, calibration and selected validation results must belong to the same T11 run')
    graphs = [r['graph'] for r in rows]
    values, sizes = measure(rt, nets['gnn'], graphs, norm, ref['state_sha256'])
    jobs = []
    for record in layouts:
        lid = record['layout_id']
        for k in COUNTS:
            name = f'l{lid:06d}_k{k}'
            old = verified(SELECTION/'proposals'/(name+'.json'))
            require(old['sha256'] == plan['groups'][name] and old['record'] == record
                    and old['k'] == k and len(old['rows']) == 8, 'Inconsistent validation layout')
            items = []
            for i, orig in enumerate(old['rows']):
                j = len(jobs)*8 + i
                graph = graphs[j]
                require(orig['id'] == rows[j]['id'] and graph['split'] == 'validation'
                        and (graph['layout_id'],graph['n_public'],graph['case_index']) == (lid,k,i)
                        and orig['bounds'] == graph['physical_bounds'] and graph['order'] == old['order']
                        and orig['has_label'] == (rows[j]['label'] is not None), 'Wrong validation input')
                # Record differences before and after applying the
                # same calibration to both outputs.
                raw = {mode:seq[j].tolist() for mode,seq in values.items()}
                final = {mode:calibrated(a,delta,orig['bounds']).tolist() for mode,a in raw.items()}
                # An active GNN must exactly reproduce both T11 outputs
                # before any difference is attributed to removing messages.
                require(raw['on'] == orig['allocations'][raw_id] and
                        final['on'] == orig['allocations'][vid], f"GNN output differs from T11: {orig['id']}")
                items.append(dict(id=orig['id'], has_label=orig['has_label'], raw=raw, final=final))
            jobs.append(signed(dict(profile=PROFILE, group=name, layout_id=lid, k=k,
                        cases=record['cases'], order=old['order'], rows=items, chosen=vid,
                        t11_sha256=t11['sha256'], prior_sha256=seal['groups'][name])))
    require(len(jobs) == 64 and len(rows) == 512 and sum(not r['has_label'] for job in jobs
            for r in job['rows']) == t11['missing_labels'], 'Incomplete validation set')
    source = {f:digest(HERE/f,text=True) for f in ('__init__.py','network.py','experiment.py','report.py','run.py')}
    meta = signed(dict(profile=PROFILE, stage='T12', split='validation', test_used=False,
        selected=selected, t11_sha256=t11['sha256'], environment=plan['environment'],
        input_sha256=t10['selection_sha256'], normalizer_sha256=t11['normalizer_sha256'],
        samples_per_group=P['samples']['model'], bank_stream=P['streams']['model'],
        cases=len(rows), unlabeled=t11['missing_labels'], groups={j['group']:j['sha256'] for j in jobs},
        source=source, message_statistics=sizes, raw_before_delta=True, trained_again=False,
        modes=['on','off'], intervention='zero message outputs in both layers before aggregation',
        controls=['weights_and_inputs_unchanged','replay_T11','restored_forward','zero_edge_mask','T05_silence']))
    return meta, jobs


def evaluate(job):
    # Fix both allocations before drawing validation samples. No PSO refinement is involved.
    rt = runtime()
    config, layout = layout_for(rt, job['layout_id'], job['k'])
    bank = fading(rt, config, layout, 'model')
    rows = []
    for case, item in zip(job['cases'], job['rows'], strict=True):
        ev = Evaluator(rt, config, layout, bank, job['order'], case)
        # Both modes share a single evaluator, making the fading realizations identical.
        pair = {mode:ev.assess(item['final'][mode]) for mode in ('on','off')}
        rows.append(dict(id=item['id'], **pair))
    return signed(dict(profile=PROFILE, group=job['group'], parent=job['sha256'], rows=rows))


def validate(job, block):
    from physics_update.radio import RadioState
    from physics_update.v2.radio import with_power, allocation_domain
    from ..checks import check_score
    key = job['group']
    require(block['profile'] == PROFILE and block['group'] == key and block['parent'] == job['sha256'],
            'Saved comparison belongs to another model or input')
    previous = get_result('model', key, job['prior_sha256'])
    config, layout = layout_for(runtime(), job['layout_id'], job['k'])
    for case, item, scored, old in zip(job['cases'],job['rows'],block['rows'],previous['rows'],strict=True):
        require(item['id'] == scored['id'] == old['id'], 'Changed order of validation cases')
        cfg = with_power(config,layout,case['power_dbm'])
        state = RadioState.from_config(cfg, layout)
        domain = allocation_domain(cfg,layout)
        for mode in ('on','off'):
            check_score(job,case,'model',scored[mode],item['final'][mode],state,domain)
        # Confirm that the active mode reproduces the original physical assessment from T11.
        require(compact(scored['on']) == compact(old['results'][job['chosen']]),
                f"Replayed assessment differs from T11: {scored['id']}")
        if item['final']['on'] == item['final']['off']:
            require(scored['on'] == scored['off'], 'Different scores for identical allocations')


def calculate(jobs, workers):
    pending, queue = {}, iter(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        def submit():
            job = next(queue, None)
            if job is not None:
                pending[pool.submit(evaluate,job)] = job
        for _ in range(workers):
            submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                job = pending.pop(task)
                block = task.result()
                submit()
                yield job, block


def compare(meta, jobs, workers, read_only):
    fixed(OUT/'inputs', {'manifest.json':encoded(meta),
                         'allocations.jsonl':''.join(compact(j) for j in jobs)}, read_only)
    done, todo = {}, []
    complete = (OUT/'report').exists()
    for job in jobs:
        key = job['group']
        path = OUT/'groups'/key/'scores.json'
        require(path.resolve() == path, 'Unexpected results path')
        # Resume only groups that pass the same per-case replay checks.
        if path.exists():
            block = verified(path)
            validate(job,block)
            done[key] = block
        else:
            require(not (read_only or complete), f'Missing validation group: {key}')
            todo.append(job)
    print(f'T12: {len(done)}/64 groups already saved',flush=True)
    if todo:
        for job, result in calculate(todo,min(workers,len(todo))):
            key = job['group']
            validate(job,result)
            fixed(OUT/'groups'/key, {'scores.json':compact(result)})
            done[key] = verified(OUT/'groups'/key/'scores.json')
            if len(done) % 8 == 0 or len(done) == 1:
                print(f'T12: {len(done)}/64 groups saved',flush=True)
    require(len(done)==64 and verified(SELECTION/'report'/'summary.json')['sha256']==meta['t11_sha256'],
            'Incomplete comparison or changed model selection')
    return [done[j['group']] for j in jobs]
