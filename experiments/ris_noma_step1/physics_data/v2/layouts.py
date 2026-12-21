"""T07. Sinh bố trí theo thứ tự mã, sàng lọc và khóa các tình huống phát triển."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np

from physics_update.v2.scenario import P, PROFILE, cases, layout_for, screen
from .storage import (check_files, encoded, environment, folder, publish, signed,
                      sources, table, verified)

# Chỉ xét hai tập phát triển. Cột cuối là mốc dừng, không bao gồm mốc đó.
RANGES = {'train': (30000, 40000, 64), 'validation': (40000, 50000, 16)}
COUNTS = [2, 3, 4, 5]
SCHEMA = 'active_ris_noma_v2_layouts_1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_plan():
    # Dấu nhận dạng của cấu hình T05 đã kiểm tra. Không dùng cấu hình nhãn cũ.
    require(PROFILE == '6e4de452eaf8db8a9ed109ecfec96a1ec495224566b48fbf8e3ef829b6ac05ed',
            'The v2 configuration differs from T05')
    for split, (first, stop, count) in RANGES.items():
        require(P['splits'][split] == dict(first=first, layouts=count, K=COUNTS)
                and stop <= P['splits']['test']['first'], 'Invalid development split')
    require(P['samples']['screen'] == 10000 and P['cases_per_layout'] == 8
            and P['root_seed'] == 7 and P['parameter_seed'] == 9173, 'Unexpected seed or design')
    require(len(set(P['streams'].values())) == len(P['streams']), 'Random streams overlap')


def draw(rt, split, pool, workers):
    first, stop, target = RANGES[split]
    rows, accepted = [], 0
    sample = partial(screen, rt, counts=COUNTS)
    while accepted < target:
        start = first + len(rows)
        # Một đợt không bao giờ xét dư mã nếu tất cả cùng đạt. map giữ thứ tự đầu vào.
        end = min(stop, start + min(workers, target - accepted))
        require(start < end, f'No more layout IDs available for {split}')
        for row in pool.map(sample, range(start, end)):
            if row['accepted']:
                row['cases'] = cases(row['layout_id'])
                accepted += 1
            else:
                row['cases'] = []
            rows.append(row)
            if (not row['accepted']) or accepted % 8 == 0:
                print(f"  {split}: {accepted}/{target} accepted, {len(rows)-accepted} rejected"
                      f" (layout {row['layout_id']})", flush=True)
    return rows


def validate_layout(rt, row):
    lid = row['layout_id']
    require(row['profile'] == PROFILE and [item['k'] for item in row['by_k']] == COUNTS,
            f'Wrong configuration or K at layout {lid}')
    xy = np.asarray(row['by_k'][-1]['receiver_xy'])
    failed = []
    for item in row['by_k']:
        k = item['k']
        expected = (7, lid, k, P['streams']['screen'], 0, 0)
        require(tuple(item['entropy']) == expected, 'Wrong screening random stream')
        c, geometry = layout_for(rt, lid, k)
        require(geometry.distance_ar_m >= c['min_link_distance_m'] and
                np.all(geometry.distance_ru_m >= c['min_link_distance_m']), 'Short link')
        np.testing.assert_array_equal(item['receiver_xy'], geometry.receiver_xy)
        np.testing.assert_array_equal(geometry.receiver_xy, np.vstack((xy[:k+1], xy[-1])))
        a, b = item['bob_gain'], item['max_public_gain']
        require(np.isfinite([a,b]).all() and min(a,b) >= 0 and 0 <= item['strongest_public_id'] < k,
                'Invalid channel mean')
        require(item['bob_strongest'] == (a > b), 'Bob ranking mismatch')
        if a <= b:
            failed.append(k)
    require(row['rejected_k'] == failed and row['accepted'] == (not failed)
            and row['reason'] == ('bob_mean_gain' if failed else None), 'Screening mismatch')
    if failed:
        require(row['cases'] == [], 'Rejected layout has operating pairs')
        return
    require(row['cases'] == cases(lid), 'Operating pairs do not match the layout seed')
    for key, interval in [('power_dbm', P['power_dbm_range']), ('xi', P['dep_range'])]:
        lo, hi = interval
        bins = sorted(int(np.floor((pair[key]-lo)*8/(hi-lo))) for pair in row['cases'])
        require(bins == list(range(8)), f'Latin hypercube mismatch at layout {lid}')


def validate(rt, snapshot):
    check_plan()
    require(snapshot['schema'] == SCHEMA and snapshot['config'] == P
            and snapshot['profile'] == PROFILE and snapshot['sources'] == sources('T07')
            and set(snapshot['splits']) == set(RANGES), 'Frozen T07 inputs differ from this version')
    for split, (first, stop, target) in RANGES.items():
        rows = snapshot['splits'][split]
        require(first + len(rows) <= stop and [r['layout_id'] for r in rows] ==
                list(range(first, first + len(rows))), f'Skipped or repeated layout in {split}')
        require(sum(r['accepted'] for r in rows) == target and rows[-1]['accepted'],
                f'Wrong stopping rule in {split}')
        for row in rows:
            validate_layout(rt, row)


def accepted(snapshot, split):
    """Chỉ lấy những mã đã khóa, không sinh lại theo khoảng mã liên tiếp."""
    if split not in RANGES:
        raise ValueError('Only train and validation are available')
    return [r for r in snapshot['splits'][split] if r['accepted']]


def exports(snapshot):
    totals, checks, scenarios = {}, [], []
    for split in RANGES:
        rows = snapshot['splits'][split]
        ids = [r['layout_id'] for r in accepted(snapshot, split)]
        totals[split] = dict(screened=len(rows), accepted=len(ids), rejected=len(rows)-len(ids),
                             layouts=ids, cases=len(ids)*len(COUNTS)*8,
                             cases_per_k={str(k): len(ids)*8 for k in COUNTS})
        for row in rows:
            for stat in row['by_k']:
                base = dict(split=split, layout_id=row['layout_id'], k=stat['k'])
                checks.append(dict(base, bob_gain=stat['bob_gain'],
                                   max_public_gain=stat['max_public_gain'],
                                   strongest_public_index_0=stat['strongest_public_id'],
                                   bob_strongest=stat['bob_strongest'],
                                   layout_accepted=row['accepted'], reason=row['reason']))
                scenarios.extend(dict(base, **pair) for pair in row['cases'])
    require(len(scenarios) == 2560, 'Wrong number of development cases')
    summary = dict(snapshot_sha256=snapshot['sha256'], splits=totals,
                   total_cases=len(scenarios), samples_per_layout_k=P['samples']['screen'],
                   test_generated=False, pso_runs=0, labels_generated=False)
    return {'summary.json': encoded(summary), 'screening.csv': table(checks),
            'cases.csv': table(scenarios)}


def load_layouts(rt):
    path = folder(rt, 'datasets', 'layouts')
    data = verified(path / 'layouts.json')
    validate(rt, data)
    check_files(path, exports(data))
    return data


def prepare(rt, workers):
    check_plan()
    path = folder(rt, 'datasets', 'layouts')
    if path.exists():
        print('Checking existing T07 data without overwriting it.', flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            splits = {name: draw(rt, name, pool, workers) for name in RANGES}
        data = signed(dict(schema=SCHEMA, profile=PROFILE, config=P, environment=environment(),
                           sources=sources('T07'), splits=splits))
        validate(rt, data)
        publish(path, {'layouts.json': encoded(data), **exports(data)})
    data = load_layouts(rt)
    for name, rows in data['splits'].items():
        count = len(accepted(data, name))
        print(f"{name}: screened={len(rows)}, accepted={count}, rejected={len(rows)-count},"
              f" cases={count*len(COUNTS)*8}")
    print('Total: 2560 cases. No test layouts, PSO runs or labels generated.')
    print(path)
    print('T07 LAYOUTS PASSED')
