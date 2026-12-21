"""Báo cáo đủ tình huống, tách từng K. Chỉ dùng nhãn đã khóa để kiểm định."""
from collections import Counter, defaultdict
from statistics import fmean

from physics_update.v2.scenario import PROFILE
from ..layouts import require
from ..storage import encoded, signed, table
from .compute import ROLES
from .protocol import EXPECTED, RESULTS, compact, fixed, load_examples, read_group


def mean_or_none(values):
    return fmean(values) if values else None


def case_status(base, case, search, sel, test):
    p = search['pso']
    choice = sel['assessment']
    audit = test['assessment']
    chosen = sel['label'] is not None
    require(chosen == (audit is not None) and chosen == (p['search_feasible'] and choice['passed']),
            'Search, label and audit counts disagree')
    y = p['allocation']
    return dict(**base, **case, seed=p['seed'], budget=p['budget'], seconds_pso=p['seconds_pso'],
                mb=y[0], public_shares_by_id=compact(y[1:-1]).strip(), s=y[-1],
                public_sic_order_0=compact(p['order']).strip(),
                search_feasible=p['search_feasible'], search_dep_gamma=p['search_dep'],
                search_target=p['search_target'], search_bob_rate=p['search_bob_rate'],
                selection_passed=choice['passed'], selection_dep_empirical=choice['dep_empirical'],
                selection_dep_gamma=choice['dep_gamma'], selection_bob_rate=choice['bob_rate'],
                selection_failed=','.join(choice['failed']), selected=chosen,
                missing_reason=sel['missing_reason'], audited=chosen,
                audit_passed=audit['passed'] if chosen else None,
                audit_dep_empirical=audit['dep_empirical'] if chosen else None,
                audit_dep_gamma=audit['dep_gamma'] if chosen else None,
                audit_bob_rate=audit['bob_rate'] if chosen else None,
                audit_failed=','.join(audit['failed']) if chosen else None)


def counts(rows):
    n = len(rows)
    selected = sum(r['selected'] for r in rows)
    passed = sum(r['audit_passed'] is True for r in rows)
    return dict(inputs=n, pso_runs=n, evaluations=sum(r['budget'] for r in rows),
                feasible_searches=sum(r['search_feasible'] for r in rows),
                selection_passed=sum(r['selection_passed'] for r in rows),
                selected=selected, missing=n-selected, label_coverage=selected/n,
                audited=sum(r['audited'] for r in rows), audit_passed=passed,
                audit_failed=selected-passed, audit_pass_fraction=passed/selected if selected else None)


def reasons(rows):
    missing = Counter(r['missing_reason'] for r in rows if not r['selected'])
    failed = Counter(r['audit_failed'] for r in rows if r['audit_passed'] is False)
    return dict(missing_by_reason=dict(missing), audit_failed_by_reason=dict(failed))


def finish(plan, jobs, seals, read_only):
    examples = {s: iter(load_examples(s)) for s in EXPECTED}
    example_layout = next(j['layout_id'] for j in jobs if j['split'] == 'validation')
    statuses, example = [], []
    curves = defaultdict(list)
    rank_changes = Counter()
    for job in jobs:
        name, split, k = job['group'], job['split'], job['k']
        base = dict(split=split, layout_id=job['layout_id'], k=k)
        batches = []
        for role in ROLES:
            block = read_group(role, job, seals[role]['groups'][name])
            if not block['rank']['bob_strongest']:
                rank_changes[split, k, role] += 1
            batches.append(block['rows'])
        for case, src, sel, aud in zip(job['record']['cases'], *batches, strict=True):
            p = src['pso']
            i = case['case_index']
            expected = dict(id=f'{name}_c{i:02d}', graph=src['graph'], label=sel['label'],
                            missing_reason=sel['missing_reason'])
            require(next(examples[split]) == expected, 'Training data changed after label selection')
            statuses.append(case_status(base, case, src, sel, aud))
            for h in p['history']:
                key = (split, k, h['sweep'])
                rates = curves[key]
                if h['gbest_feasible']:
                    rates.append(h['gbest_score'])
                if split == 'validation' and job['layout_id'] == example_layout and k == 5 and i == 0:
                    # H4. Giữ thứ tự công khai theo mã ở các tỷ phần và theo SIC ở tốc độ.
                    example.append(dict(**base, **case, seed=p['seed'], sweep=h['sweep'],
                        evaluations=h['evaluations'], feasible=h['gbest_feasible'],
                        bob_rate=h['gbest_score'] if h['gbest_feasible'] else None,
                        mb=h['gbest_mb'], s=h['gbest_s'], dep_gamma=h['gbest_dep_min'],
                        dep_search_target=p['search_target'], lambda_w=h['gbest_lambda_opt_w'],
                        public_shares_by_id=h['gbest_public_allocations'],
                        sic_order_0=p['order'], public_rates_sic=h['gbest_public_rates_sic'],
                        bob_outage=h['gbest_bob_outage']))
    require(all(next(it, None) is None for it in examples.values()), 'Extra entries in training data')
    totals = counts(statuses)
    require((totals['inputs'], totals['pso_runs'], totals['evaluations']) == (2560, 2560, 4608000)
            and len(curves) == 480 and len(example) == 60, 'Wrong number of starts, scores or sweeps')
    details, groups, convergence = {}, [], []
    for split, size in EXPECTED.items():
        subset = [r for r in statuses if r['split'] == split]
        require(len(subset) == size, 'Incomplete split')
        details[split] = dict(counts(subset), by_k={})
        for k in (2,3,4,5):
            part = [r for r in subset if r['k'] == k]
            require(len(part)*4 == size, 'Incorrect K counts')
            passed_rates = [r['audit_bob_rate'] for r in part if r['audit_passed']]
            rank = {r+'_groups_bob_not_strongest':rank_changes[split,k,r] for r in ROLES}
            row = dict(split=split, k=k, **counts(part), **rank,
                       audit_mean_bob_rate_pass=mean_or_none(passed_rates))
            groups.append(row)
            details[split]['by_k'][str(k)] = dict(row, **reasons(part))
            for sweep in range(1,61):
                rates = curves[split,k,sweep]
                convergence.append(dict(split=split, k=k, seed=101, sweep=sweep,
                    evaluations=30*sweep, attempts=len(part), with_solution=len(rates),
                    fraction_with_solution=len(rates)/len(part),
                    mean_best_feasible_bob_rate=mean_or_none(rates)))
    summary = signed(dict(profile=PROFILE, stage='T09', plan_sha256=plan['sha256'],
                          scope='development_labels_only', label_seed=101, test_generated=False,
                          locks={r:seals[r]['sha256'] for r in ROLES}, history_rows=2560*60,
                          h4_layout=example_layout, totals=totals, splits=details))
    files = {'summary.json': encoded(summary), 'by_k.csv': table(groups),
             'cases.csv': table(statuses), 'search_convergence.csv': table(convergence),
             'validation_k5_example.csv': table(example)}
    fixed(RESULTS, files, read_only)
    print('PSO runs: 2560, objective evaluations: 4608000, history rows: 153600')
    for row in groups:
        print(f"{row['split']} K={row['k']}: selected={row['selected']}/{row['inputs']}, "
              f"missing={row['missing']}, audit passed={row['audit_passed']}/{row['audited']}")
    for split, d in details.items():
        print(f"{split}: selected={d['selected']}/{d['inputs']}, missing={d['missing']}, "
              f"audit passed={d['audit_passed']}/{d['audited']}")
