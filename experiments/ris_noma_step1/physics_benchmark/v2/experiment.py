"""Tìm phân bổ trước, sau khi khóa toàn bộ mới sinh fading kiểm thử độc lập."""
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
from .design import ROOT, OUT, BUDGETS, NETS, START, SEEDS

_RT = _MODELS = _INFO = _NORM = None


def init_worker(stage, plan, warm_graph):
    global _RT, _INFO, _NORM, _MODELS
    _RT = open_runtime(ROOT)
    if stage == 'search':
        from physics_select.v2.report import load_selection
        from physics_update.v2.learning import predict
        _INFO, _NORM, _MODELS = load_selection(_RT)
        require(_INFO['sha256']==plan['t11'] and warm_graph['split']=='validation',
                'Model or warm-up graph changed')
        # Khởi động PyTorch bằng dữ liệu xác thực trước khi bấm giờ.
        for name in NETS:
            predict(_RT, _MODELS[name], [warm_graph], _NORM)
        _RT.module('pso')


def direct(ev, name):
    from physics_update.v2.learning import graph_for, predict
    delta = _INFO['selected'][name]['delta']
    start = perf_counter()
    graph = graph_for(ev, 'test')
    raw = predict(_RT, _MODELS[name], [graph], _NORM)[0]
    y = calibrated(raw, delta, graph['physical_bounds'])
    elapsed = perf_counter()-start
    return dict(method=name, seed=None, allocation=y.tolist(), raw=raw.tolist(), delta=delta,
                seconds_network=elapsed, seconds_pso=0., seconds=elapsed)


def search(job):
    t = perf_counter()
    c, layout, bank, order = search_context(_RT, job['record'], job['k'])
    setup = perf_counter()-t
    rows = []
    for point in job['points']:
        ev = Evaluator(_RT, c, layout, bank, order, point['case'])
        predictions = {kind:direct(ev,kind) for kind in NETS}
        runs = list(predictions.values())
        for seed in SEEDS:
            for name, budget in BUDGETS.items():
                # Tái dùng đúng dự đoán đã hiệu chỉnh. Tính chi phí dự đoán cho mỗi lượt lai.
                source = predictions.get(START.get(name))
                initial = source['allocation'] if source else None
                net = source['seconds_network'] if source else 0.
                result = solve(ev, seed, budget, initial=initial)
                runs.append(dict(result, method=name, network_start=initial,
                                 seconds_network=net, seconds=net+result['seconds_pso']))
        rows.append(dict(id=point['id'], bounds=ev.domain.array().tolist(), runs=runs))
    return dict(order=order.tolist(), bank_key=bank.key, setup_seconds=setup, rows=rows), None


def reference(point, job, run):
    # Chỉ một lượt minh họa ngưỡng, dùng nguyên cả khi lượt đó trượt.
    case = point['case']
    return (point['part']=='controlled' and job['k']==2 and case['power_dbm']==35
            and case['xi']==.85 and run['method']=='full' and run['seed']==101)


def willie(ev, score, identity):
    y = score['allocation']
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

