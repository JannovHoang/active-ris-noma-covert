"""Define the controlled sweeps and the independent sample of test layouts."""
from pathlib import Path

from physics_data.v2.labels.protocol import fixed
from physics_data.v2.layouts import check_plan, require
from physics_data.v2.storage import encoded, environment, signed, verified
from physics_update.runtime import digest, read_json
from physics_update.v2.scenario import PROFILE, P, cases, screen

HERE = Path(__file__).resolve().parent
STEP = HERE.parents[1]
ROOT = STEP.parents[1]
BASE = ROOT / 'results' / 'ris_noma_12'
OUT = BASE / 'testing'
# K counts public users. K=6 is outside the range used to train and select both networks.
COUNTS = [2, 3, 4, 5, 6]
SEEDS = [101, 202, 303]
NETS = ('gnn', 'mlp')
METHODS = ('full', 'short', 'gnn', 'mlp', 'gnn_pso', 'mlp_pso')
PSO_METHODS = ('full', 'short', 'gnn_pso', 'mlp_pso')
START = {'gnn_pso': 'gnn', 'mlp_pso': 'mlp'}
# The old test informed the choice of input features. Reserve a new ID
# range for evaluation and leave the original T09 configuration unchanged.
FIRST, NUMBER = 60000, 40
N_FIXED = 19


def method_budgets(short):
    require(short in P['short_budgets'] and P['short_budgets']==[150,300,450],
            'Missing or invalid T11 budget')
    # Every short method gets the budget chosen at T11. Full PSO uses 30 particles x 60 sweeps.
    return {name: (1800 if name=='full' else short) for name in PSO_METHODS}


def grid():
    # Store controlled DEP targets as integer percentages until duplicates are removed. The
    # DEP, power and user-count sweeps share points. A set reduces them to 19 distinct cases.
    cells = {(k, 35, p) for k in (2, 6) for p in (75, 80, 85, 90, 95)}
    cells.update((2, power, 85) for power in (30, 32, 34, 35, 36, 38, 40))
    cells.update((k, 35, 85) for k in COUNTS)
    result = {k: [] for k in COUNTS}
    for k, power, dep in sorted(cells):
        # Reserve indices 0 through 7 for Latin hypercube samples. Controlled cases start at 8.
        result[k].append(dict(case_index=8+len(result[k]), power_dbm=float(power), xi=dep/100))
    require([len(result[k]) for k in COUNTS] == [11, 1, 1, 1, 5] and len(cells) == N_FIXED,
            'Unexpected controlled grid')
    return result


def identities():
    paths = sorted(HERE.glob('*.py'))
    return {p.name: digest(p, text=True) for p in paths}


def preflight():
    from compact12.selection.pipeline import code_identity
    from compact12.selection.inputs import training_inputs, OUT as selection
    from compact12.selection.report import load_selection
    check_plan()
    require(selection.parent == BASE and OUT.resolve() == OUT, 'Wrong repository or redirected path')
    # Verify the original v2 input configuration first. The new test split is set below.
    require(P['splits']['test'] == dict(first=50000, layouts=NUMBER, K=COUNTS)
            and P['evaluation_seeds'] == SEEDS and P['samples']['test'] == 100000
            and P['pso']['swarm_size'] == 30 and P['pso']['sweeps'] == 60,
            'T13 is not configured for the agreed test')
    require(read_json(selection/'protocol'/'sources.json') == code_identity(), 'T11 source changed')
    rt, t10, norm, training, examples, _ = training_inputs()
    s, saved_norm, models = load_selection(rt)
    a = verified(BASE/'ablation'/'report'/'summary.json')
    require(s['stage'] == 'T11' and s['training_sha256'] == t10['sha256']
            and s['training_report_sha256'] == training['sha256'] and norm == saved_norm
            and s['short_budget'] in P['short_budgets'] and s['full_budget'] == 1800 and s['pso_seeds'] == SEEDS
            and not s['test_used'] and set(models) == set(NETS), 'T11 does not match T10')
    # Require the same T11 GNN that was replayed in the active branch of the T12 comparison.
    require(a['stage'] == 'T12' and a['split'] == 'validation' and not a['test_used']
            and a['t11_sha256'] == s['sha256'] and a['gnn_id'] == s['selected']['gnn']['id']
            and a['inputs'] == 512 and a['passed_on'] == s['selected']['gnn']['passed'],
            'T12 does not correspond to the selected GNN')
    selected = {}
    for name in NETS:
        r = s['selected'][name]
        ref = r['checkpoint']
        selected[name] = dict(seed=ref['seed'], epoch=ref['epoch'], delta=r['delta'],
                              state_sha256=ref['state_sha256'], id=r['id'])
        require(r['delta'] in P['deltas'] and ref['kind'] == name, 'Invalid T11 network')
    # Copy the settings and change only the test split. This leaves the label manifest valid.
    test_split = dict(first=FIRST, layouts=NUMBER, K=COUNTS)
    cfg = dict(P, splits=dict(P['splits'], test=test_split))
    old_layouts = ROOT/'results'/'ris_noma_v2'/'testing'/'design'/'layouts.json'
    if old_layouts.is_file():
        previous = verified(old_layouts)
        require(all(r['layout_id'] < FIRST for r in previous['records']), 'Test IDs overlap v2')
    plan = signed(dict(stage='T13', schema='ris_noma_12_testing_1', profile=PROFILE,
        t11=s['sha256'], t12=a['sha256'], models=selected, normalizer=s['normalizer_sha256'],
        grid={str(k): c for k, c in grid().items()}, budgets=method_budgets(s['short_budget']), seeds=SEEDS,
        settings=cfg, methods=list(METHODS), environment=environment(), sources=identities(),
        sample_sizes={'controlled': N_FIXED, 'sampled': NUMBER*len(COUNTS)*8}))
    return rt, plan, examples[0]['graph']


def obtain_layouts(rt, plan, read_only):
    root = OUT/'design'
    if not root.exists():
        require(not read_only and not any((OUT/x).exists() for x in ('search','audit','report')),
                'Missing frozen test design')
        records, count, lid = [], 0, FIRST
        while count < NUMBER:
            require(lid < FIRST+10000, 'Exhausted reserved test layout IDs')
            # Screen layouts in ID order before running any optimizer. Bob must have the
            # largest mean effective signal gain at every tested K for a layout to be accepted.
            row = screen(rt, lid, COUNTS)
            row['cases'] = cases(lid) if row['accepted'] else []
            records.append(row)
            count += int(row['accepted'])
            if not row['accepted'] or count == 1 or count % 5 == 0:
                print(f"T13 layouts: accepted {count}/{NUMBER}, rejected {len(records)-count}, "
                      f"last ID {lid}", flush=True)
            lid += 1
        data = signed(dict(profile=PROFILE, protocol=plan['sha256'], records=records))
        fixed(root, {'layouts.json':encoded(data)})
    data = verified(root/'layouts.json')
    records = data['records']
    accepted = [r for r in records if r['accepted']]
    require(data['protocol']==plan['sha256'] and len(accepted)==NUMBER and records[-1]['accepted'],
            'Test layouts do not match this protocol')
    for lid, record in enumerate(records, FIRST):
        rows = record['by_k']
        failed = [r['k'] for r in rows if not r['bob_strongest']]
        require(record['profile']==PROFILE and record['layout_id']==lid
                and record['accepted']==(not failed) and record['rejected_k']==failed
                and [x['k'] for x in rows]==COUNTS
                and record['cases']==(cases(lid) if not failed else []), 'Changed test design')
        # Keep Bob and the same first K public users. Willie is always the last receiver.
        all_xy = rows[-1]['receiver_xy']
        for r in rows:
            k = r['k']
            require(r['receiver_xy']==all_xy[:k+1]+all_xy[-1:]
                    and r['bob_strongest']==(r['bob_gain']>r['max_public_gain'])
                    and r['entropy']==[P['root_seed'],lid,k,P['streams']['screen'],0,0],
                    f'Inconsistent coordinates or screening for {lid}, K={k}')
    return data, accepted


def make_jobs(plan, design, accepted):
    jobs, names = [], set()
    for pos, record in enumerate(accepted):
        lid = record['layout_id']
        for k in COUNTS:
            group = f'l{lid:06d}_k{k}'
            points = []
            # The first accepted layout supplies the controlled cases. All 40 layouts also supply
            # eight sampled operating points per K, giving 40 x 5 x 8 = 1,600 sampled cases.
            for part, pairs in (('controlled', plan['grid'][str(k)] if pos==0 else []),
                                ('sampled', record['cases'])):
                for case in pairs:
                    uid = f"{part}_{group}_c{case['case_index']:02d}"
                    require(uid not in names, 'Repeated situation')
                    names.add(uid)
                    points.append(dict(part=part, id=uid, case=case))
            jobs.append(signed(dict(profile=PROFILE, design=design['sha256'], group=group,
                layout_id=lid, k=k, record=record, points=points, budgets=plan['budgets'])))
    # Each of the 200 layout and K groups carries all six methods for its own cases.
    require(len(jobs)==NUMBER*len(COUNTS) and len(names)==sum(plan['sample_sizes'].values()),
            'Incomplete test design')
    return jobs

