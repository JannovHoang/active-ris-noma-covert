"""Search first and evaluate the saved allocations on independent test fading afterward."""
from io import BytesIO
from time import perf_counter
from hashlib import sha256
import numpy as np

from physics_data.v2.layouts import require
from physics_data.v2.storage import verified
from physics_update.v2.scenario import PROFILE, open_runtime, search_context, layout_for, fading
from physics_update.v2.evaluator import Evaluator
from physics_update.v2.radio import calibrated
from physics_update.v2.search import solve
from .design import ROOT, OUT, NETS, START, SEEDS

_RT = _MODELS = _INFO = _NORM = None


def init_worker(stage, plan, warm_graph):
    global _RT, _INFO, _NORM, _MODELS
    _RT = open_runtime(ROOT)
    if stage == 'search':
        from compact12.selection.report import load_selection
        from compact12.features import predict
        _INFO, _NORM, _MODELS = load_selection(_RT)
        require(_INFO['sha256']==plan['t11'] and warm_graph['split']=='validation',
                'Model or warm-up graph changed')
        # Warm up PyTorch on a validation graph before measuring inference time.
        for name in NETS:
            predict(_RT, _MODELS[name], [warm_graph], _NORM)
        _RT.module('pso')


def direct(ev, name):
    from compact12.features import graph_for, predict
    delta = _INFO['selected'][name]['delta']
    # Include graph construction, normalization, inference and calibration in the network time.
    start = perf_counter()
    graph = graph_for(ev, 'test')
    # Normal inference keeps both GNN message layers active. T12 hooks are local to its test.
    raw = predict(_RT, _MODELS[name], [graph], _NORM)[0]
    # Apply the T11 correction once using this case's own power bounds.
    y = calibrated(raw, delta, graph['physical_bounds'])
    elapsed = perf_counter()-start
    return dict(method=name, seed=None, allocation=y.tolist(), raw=raw.tolist(), delta=delta,
                seconds_network=elapsed, seconds_pso=0., seconds=elapsed)


def search(job):
    t = perf_counter()
    # All six methods share geometry, SIC order and search samples within a case.
    c, layout, bank, order = search_context(_RT, job['record'], job['k'])
    setup = perf_counter()-t
    rows = []
    for point in job['points']:
        ev = Evaluator(_RT, c, layout, bank, order, point['case'])
        # Predict once per direct method. Only the four PSO methods repeat for the three seeds.
        predictions = {kind:direct(ev,kind) for kind in NETS}
        runs = list(predictions.values())
        for seed in SEEDS:
            for name, budget in job['budgets'].items():
                # Reuse the calibrated allocation as the first particle and include
                # the network time in the reported cost of every hybrid run.
                source = predictions.get(START.get(name))
                initial = source['allocation'] if source else None
                net = source['seconds_network'] if source else 0.
                # In physics_update/v2/search.py, solve evaluates 30 particles per
                # sweep. Evaluator.evaluate ranks candidates using Bob's rate and
                # violations on search samples, with a Gamma DEP target of xi + 0.01.
                # For example, 150 evaluations buy five sweeps per seed.
                result = solve(ev, seed, budget, initial=initial)
                runs.append(dict(result, method=name, network_start=initial,
                                 seconds_network=net, seconds=net+result['seconds_pso']))
        rows.append(dict(id=point['id'], bounds=ev.domain.array().tolist(), runs=runs))
    return dict(order=order.tolist(), bank_key=bank.key, setup_seconds=setup, rows=rows), None


def reference(point, job, run):
    # Use the same predefined full PSO trial for the Willie figure even if it fails the audit.
    case = point['case']
    return (point['part']=='controlled' and job['k']==2 and case['power_dbm']==35
            and case['xi']==.85 and run['method']=='full' and run['seed']==101)


def willie(ev, score, identity):
    y = score['allocation']
    # V0 is Willie's received power without the covert stream. V1 includes the covert stream.
    # Save both sets of observations so T14 can reconstruct the empirical detector curve.
    v0, v1 = ev.observations(y)
    _, fit = ev._gamma(score['power'], y[0])
    output = BytesIO()
    np.savez_compressed(output, v0_w=v0, v1_w=v1)
    blob = output.getvalue()
    meta = dict(id=identity, method='full', seed=101, sample_count=len(v0), shift_w=ev.w_noise,
                gamma=fit, allocation=y, dep_empirical=score['dep_empirical'],
                dep_gamma=score['dep_gamma'], threshold_empirical_w=score['lambda_empirical_w'],
                threshold_gamma_w=score['lambda_gamma_w'], sha256_npz=sha256(blob).hexdigest())
    return meta, blob


def load_group(stage, job, expected=None):
    path = OUT/stage/job['group']/'result.json'
    require(path.resolve()==path, 'Unexpected path')
    block = verified(path)
    require(block['job']==job['sha256'] and block['stage']==stage
            and block['group']==job['group'] and (expected is None or block['sha256']==expected),
            f"Changed group {stage}/{job['group']}")
    return block


def audit(job, previous):
    block = load_group('search', job, previous)
    t = perf_counter()
    c, layout = layout_for(_RT, job['layout_id'], job['k'])
    # The test stream is independent of the samples used to optimize the allocation.
    bank = fading(_RT, c, layout, 'test')
    setup = perf_counter()-t
    require(list(bank.key)!=block['bank_key'], 'Test and optimization streams overlap')
    rows, ref, blob = [], None, None
    for point, row in zip(job['points'], block['rows'], strict=True):
        ev = Evaluator(_RT, c, layout, bank, np.asarray(block['order']), point['case'])
        require(point['id']==row['id'] and ev.domain.array().tolist()==row['bounds'],
                'Inconsistent inputs during independent assessment')
        results = []
        for run in row['runs']:
            start = perf_counter()
            # Evaluator.assess recomputes rates, SIC, outage and the minimum
            # empirical DEP on 100,000 test samples. It tests DEP against xi
            # without the search margin and leaves the allocation fixed.
            a = ev.assess(run['allocation'])
            duration = perf_counter()-start
            results.append(dict(a, method=run['method'], seed=run['seed'], seconds_audit=duration))
            if reference(point, job, run):
                require(ref is None, 'Duplicate threshold reference')
                ref, blob = willie(ev, a, point['id'])
        rows.append(dict(id=point['id'], results=results))
    return dict(order=block['order'], bank_key=bank.key, setup_seconds=setup,
                rows=rows, reference=ref), blob


def compute(stage, job, previous, workers):
    from physics_data.v2.storage import signed
    started = perf_counter()
    payload, blob = search(job) if stage=='search' else audit(job,previous)
    return signed(dict(profile=PROFILE, stage=stage, group=job['group'], job=job['sha256'],
                       previous=previous, workers=workers, seconds_group=perf_counter()-started,
                       **payload)), blob

