"""T08. Tái hiện phép thử biên trên bốn bố trí tách khỏi mọi tập chính."""
from contextlib import contextmanager
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean

from physics_update.v2.evaluator import Evaluator
from physics_update.v2.scenario import P, open_runtime, screen, search_context, fading, cases
from physics_update.v2.search import solve

# Giữ nguyên mã luồng của phép thử thăm dò, tách khỏi luồng chính.
STREAMS = dict(screen=85100, search=85101, selection=85102,
               pso=85103, initial=85104, parameters=16005)
LIDS = (975001, 975002, 975003, 975004)
KS = (2, 3, 4, 5)
SEEDS = (101, 202, 303)
MAIN = ((0., 0.), (.01, 0.))


def settings(lid, k):
    if lid in LIDS[:2] and k in (2, 5):
        return tuple(product((0., .01, .02, .03), (0., .01)))
    return MAIN


def jobs():
    # Chia theo seed để chạy tiếp theo nhóm nhỏ nếu người dùng dừng giữa chừng.
    return sorted(product(LIDS, KS, SEEDS), key=lambda j: -len(settings(*j[:2])))


@contextmanager
def probe_only():
    """Mỗi tiến trình con có bộ tham số riêng. Không sửa tệp cấu hình trên đĩa."""
    old = P['streams'], P['dep_search_margin'], P['qos_search_margin']
    try:
        P['streams'] = {**old[0], **STREAMS}
        yield
    finally:
        P['streams'], P['dep_search_margin'], P['qos_search_margin'] = old


@lru_cache(maxsize=1)
def runtime():
    return open_runtime(Path(__file__).resolve().parents[4])


def run_group(job):
    lid, k, seed = job
    if job not in jobs():
        raise ValueError("Layout or seed outside the isolated margin experiment")
    rt = runtime()
    rows = []
    with probe_only():
        record = screen(rt, lid, [k])
        c, layout, bank, order = search_context(rt, record, k)
        selection = fading(rt, c, layout, 'selection')
        # Tất cả các mức biên dùng cùng kênh, thứ tự SIC và số ngẫu nhiên PSO.
        for case in cases(lid):
            search = Evaluator(rt, c, layout, bank, order, case)
            judge = Evaluator(rt, c, layout, selection, order, case)
            for md, mq in settings(lid, k):
                P['dep_search_margin'], P['qos_search_margin'] = md, mq
                sol = solve(search, seed, 1800)
                result = judge.assess(sol['allocation'])
                last = sol['history'][-1]
                if (sol['search_target'] != case['xi'] + md or sol['search_qos'] != [.2 + mq]*k
                        or result['checks']['dep'] != (result['dep_empirical'] >= case['xi'])
                        or result['checks']['public_qos'] != (min(result['public_rates_sic']) >= .2)
                        or result['samples'] != 100000 or sol['search_samples'] != 10000
                        or last['evaluations'] != 1800 or sol['search_entropy'] == result['entropy']):
                    raise ArithmeticError("Incorrect margin, independent assessment or budget")
                rows.append(dict(layout_id=lid, k=k, seed=seed, **case, dep_margin=md, qos_margin=mq,
                                 feasible=sol['search_feasible'], gamma_search=sol['search_dep'],
                                 allocation=sol['allocation'], bob_rate=result['bob_rate'],
                                 gamma_independent=result['dep_gamma'], empirical=result['dep_empirical'],
                                 failed=result['failed'], passed=result['passed']))
    return rows


def summarize(rows):
    """Cặp so sánh phải trùng bố trí, K, tham số và seed. Chỉ lấy tốc độ khi đạt."""
    results = {}
    for k in KS:
        paired = {}
        for md, mq in MAIN:
            paired[md] = {(r['layout_id'], r['case_index'], r['seed']): r for r in rows
                          if (r['k'], r['dep_margin'], r['qos_margin']) == (k, md, mq)}
        left, right = paired.values()
        if len(left) != 96 or left.keys() != right.keys():
            raise ValueError('Missing paired PSO runs')
        common = [key for key in left if left[key]['passed'] and right[key]['passed']]
        comparison = []
        for md, group in paired.items():
            passed = [key for key, row in group.items() if row['passed']]
            comparison.append(dict(dep_margin=md, qos_margin=0., attempts=len(group),
                                   search_feasible=sum(r['feasible'] for r in group.values()),
                                   passed=len(passed), failed=len(group)-len(passed),
                                   seed101_passed=sum(key[2] == 101 for key in passed),
                                   cases_with_a_pass=len({key[:2] for key in passed}),
                                   mean_rate_on_paired_passes=fmean(group[key]['bob_rate']
                                                                    for key in common) if common else None))
        results[str(k)] = dict(both_passed=len(common), margins=comparison)
    extra = []
    for k in (2, 5):
        for md, mq in settings(LIDS[0], k):
            part = [r for r in rows if r['layout_id'] in LIDS[:2] and
                    (r['k'], r['dep_margin'], r['qos_margin']) == (k, md, mq)]
            rates = [r['bob_rate'] for r in part if r['passed']]
            if len(part) != 48:
                raise ValueError('Missing PSO trials on the first two layouts')
            extra.append(dict(k=k, dep_margin=md, qos_margin=mq, attempts=len(part),
                              passed=len(rates), mean_rate_pass=fmean(rates) if rates else None))
    return dict(attempts=len(rows), main_four_layouts=results, first_two_layouts=extra)


def replay(rt, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    from physics_update.v2.checks import check_bounds, check_detector
    from physics_update.v2.scenario import PROFILE
    from .layouts import load_layouts, require
    from .storage import (check_files, encoded, environment, folder, publish, signed,
                          sources, verified)

    snapshot = load_layouts(rt)
    check_bounds(rt)
    check_detector()
    require(all(r['layout_id'] not in LIDS for split in snapshot['splits'].values() for r in split)
            and not (set(STREAMS.values()) & set(P['streams'].values())), 'Probe data overlap')
    path = folder(rt, 'results', 'margin_probe')
    signature = dict(profile=PROFILE, stage='T08', scope='margin_probe_only',
                     layouts_sha256=snapshot['sha256'], sources=sources('T08'),
                     environment=environment(), streams=STREAMS)
    path.mkdir(parents=True, exist_ok=True)
    todo = []
    records = {}

    def read_group(job):
        lid, k, seed = job
        return path / f'g_{lid}_{k}_{seed}'

    def collect(job):
        data = verified(read_group(job) / 'trials.json')
        if any(data.get(key) != value for key, value in signature.items()):
            raise ValueError(f'Old or incompatible T08 batch {job}')
        lid, k, seed = job
        expected = [(*job, i, md, mq) for i in range(8) for md, mq in settings(lid, k)]
        ids = [(r['layout_id'], r['k'], r['seed'], r['case_index'],
                r['dep_margin'], r['qos_margin']) for r in data['rows']]
        require(ids == expected, f'Incomplete probe batch {job}')
        records[job] = data['rows']

    for job in jobs():
        if read_group(job).exists():
            collect(job)
        else:
            todo.append(job)
    print(f'T08: {len(records)}/48 groups saved. These PSO runs are separate from labels.', flush=True)
    if todo:
        # spawn giữ tham số thử nghiệm riêng cho từng tiến trình, kể cả trên Windows.
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
            futures = {pool.submit(run_group, job): job for job in todo}
            for future in as_completed(futures):
                job = futures[future]
                payload = signed(dict(signature, rows=future.result()))
                publish(read_group(job), {'trials.json': encoded(payload)})
                collect(job)
                print(f'T08: {len(records)}/48 groups saved', flush=True)

    rows = [row for job in sorted(records) for row in records[job]]
    require(len(rows) == 1344 and P['dep_search_margin'] == .01
            and P['qos_search_margin'] == 0., 'Incomplete probe or altered main configuration')
    summary = summarize(rows)
    report = {'summary.json': encoded(signed(dict(signature, **summary)))}
    if (path / 'report').exists():
        check_files(path / 'report', report)
    else:
        publish(path / 'report', report)
    for k, group in summary['main_four_layouts'].items():
        a, b = group['margins']
        print(f"K={k}: margin 0 -> {a['passed']}/96, margin 0.01 -> {b['passed']}/96"
              f" (seed 101: {a['seed101_passed']}/32 and {b['seed101_passed']}/32)")
    print(path / 'report' / 'summary.json')
    print('T08 PROBE COMPLETE - compare with the separate margin study before T09')
