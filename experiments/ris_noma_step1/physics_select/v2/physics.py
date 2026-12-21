"""Chấm các phân bổ đã cố định bằng bộ mẫu riêng của mỗi giai đoạn."""
from functools import lru_cache
from physics_data.v2.layouts import require
from physics_data.v2.storage import signed
from physics_update.v2.evaluator import Evaluator
from physics_update.v2.scenario import PROFILE, fading, layout_for, open_runtime
from .inputs import ROOT


@lru_cache(maxsize=1)
def runtime():
    return open_runtime(ROOT)


def model_group(job):
    rt = runtime()
    k, lid = job['k'], job['layout_id']
    c, layout = layout_for(rt, lid, k)
    bank = fading(rt, c, layout, 'model')
    rows = []
    for case, item in zip(job['record']['cases'], job['rows'], strict=True):
        ev = Evaluator(rt, c, layout, bank, job['order'], case)
        require(ev.domain.array().tolist() == item['bounds'], 'Input bounds differ from T09')
        results = {vid:ev.assess(a) for vid, a in item['allocations'].items()}
        rows.append(dict(id=item['id'], results=results))
    return signed(dict(profile=PROFILE, stage='model', group=job['group'],
                       parent=job['sha256'], rows=rows))


def budget_jobs(jobs, plan, models):
    """Bốn bố trí xác thực đầu tiên. Mỗi nhóm giữ đủ tám cặp vận hành."""
    from .inputs import KINDS
    chosen = {kind:models['chosen'][kind]['id'] for kind in KINDS}
    group_jobs = []
    for j in jobs:
        if j['layout_id'] not in plan['budget_layout_ids']:
            continue
        starts = [dict(id=r['id'], initial={k:r['allocations'][vid] for k,vid in chosen.items()})
                  for r in j['rows']]
        group_jobs.append(signed(dict(profile=PROFILE, group=j['group'], k=j['k'],
            layout_id=j['layout_id'], order=j['order'], record=j['record'], rows=starts,
            proposals_sha256=j['sha256'], model_choice_sha256=models['sha256'])))
    require(len(group_jobs) == 16, 'Budget selection expects four layouts with four K values')
    return group_jobs


def methods():
    from .inputs import FULL, BUDGETS, SHORT
    yield ('full', FULL)
    for budget in BUDGETS:
        for method in SHORT:
            yield (method, budget)


def seed_job(job, seed):
    from .inputs import SEEDS
    require(seed in SEEDS, 'Unknown evaluation seed')
    return dict(job, seed=seed, key=f"{job['group']}_s{seed}")


def search_group(job):
    """Dùng chung bầy ngẫu nhiên và luồng cập nhật ứng với mỗi seed."""
    from physics_update.v2.scenario import search_context
    from physics_update.v2.search import solve
    rt = runtime()
    c, layout, bank, order = search_context(rt, job['record'], job['k'])
    require(order.tolist() == job['order'], 'SIC order differs from the frozen input')
    rows = []
    for case, item in zip(job['record']['cases'], job['rows'], strict=True):
        ev = Evaluator(rt, c, layout, bank, order, case)
        trials = []
        for method, n in methods():
            init = item['initial'][method[:3]] if method in ('gnn_pso','mlp_pso') else None
            result = solve(ev, job['seed'], n, initial=init)
            trials.append(dict(result, method=method, network_start=init))
        rows.append(dict(id=item['id'], trials=trials))
    return signed(dict(profile=PROFILE, stage='search', group=job['key'], seed=job['seed'],
                       parent=job['sha256'], rows=rows))


def get_result(stage, key, expected=None):
    from physics_data.v2.storage import verified
    from .inputs import OUT
    path = OUT / stage / key / 'result.json'
    require(path.resolve() == path, 'Unexpected stage file location')
    result = verified(path)
    require(result['group'] == key and result['stage'] == stage and
            (expected is None or result['sha256'] == expected), f'Changed group: {stage}/{key}')
    return result


def read_search(job):
    from .inputs import SEEDS
    return [get_result('search', f"{job['group']}_s{s}", job['search_hashes'][str(s)]) for s in SEEDS]


def scoring_jobs(jobs, seal):
    from .inputs import SEEDS
    return [dict(job, search_hashes={str(s):seal['groups'][f"{job['group']}_s{s}"] for s in SEEDS})
            for job in jobs]


def budget_group(job):
    """Không đổi phương án sau khi sinh kênh chấm. Chấm cả lượt chưa tìm được nghiệm hợp lệ."""
    rt = runtime()
    trials = read_search(job)
    c, layout = layout_for(rt, job['layout_id'], job['k'])
    bank = fading(rt, c, layout, 'budget')
    rows = []
    for i, case in enumerate(job['record']['cases']):
        ev = Evaluator(rt, c, layout, bank, job['order'], case)
        results = []
        for source in trials:
            for trial in source['rows'][i]['trials']:
                score = ev.assess(trial['allocation'])
                results.append(dict(score, seed=trial['seed'], method=trial['method'],
                    budget=trial['budget'], search_feasible=trial['search_feasible']))
        rows.append(dict(id=job['rows'][i]['id'], results=results))
    return signed(dict(profile=PROFILE, stage='budget', group=job['group'],
                       parent=job['sha256'], search_hashes=job['search_hashes'], rows=rows))


def compute(stage, job):
    return {'model':model_group, 'search':search_group, 'budget':budget_group}[stage](job)
