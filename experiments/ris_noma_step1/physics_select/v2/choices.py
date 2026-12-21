"""Xếp hạng trên xác thực. Tốc độ chỉ tính trên lượt đạt và cho từng K."""
from collections import defaultdict
from math import fsum
from physics_data.v2.labels.protocol import fixed
from physics_data.v2.layouts import COUNTS, require
from physics_data.v2.storage import encoded, signed, table
from physics_update.v2.scenario import PROFILE
from .inputs import OUT, KINDS, FULL, BUDGETS, DELTAS, variant
from .physics import get_result, methods


def stats(rows):
    require(rows, 'Missing assessments')
    good = [rate for passed, rate, _ in rows if passed]
    return dict(attempts=len(rows), passed=len(good), failed=len(rows)-len(good),
        pass_fraction=len(good)/len(rows), mean_bob_rate_pass=fsum(good)/len(good) if good else None,
        **{'failed_'+key:sum(key in fail for _, _, fail in rows)
           for key in ('dep','public_qos','bob_outage','sic')})


def score(a):
    return a['passed'], a['bob_rate'], a['failed']


def rank_key(row):
    # Khi thiếu ít nhất một K, hai cấu hình có cùng độ phủ bỏ qua tiêu chí tốc độ.
    prefix = -row['passed'], -row['covered_k']
    rate = (-row['worst_mean_bob_rate_pass'],) if row['covered_k'] == len(COUNTS) else ()
    return prefix + rate + (row['validation_weighted_loss'], row['delta'], row['epoch'],
                            row['seed'], row['id'])


def rank_models(variants, grouped):
    candidates, by_k = [], []
    for vid, v in variants.items():
        meta = {key:v[key] for key in ('kind','id','seed','slot','epoch','delta','validation_weighted_loss')}
        summary = {}
        for k in COUNTS:
            rows = grouped[vid,k]
            require(len(rows) == 128, 'Each configuration must cover every K and all 128 inputs')
            summary[k] = r = stats(rows)
            by_k.append(dict(**meta, k=k, **r))
        covered = [r['mean_bob_rate_pass'] for r in summary.values() if r['passed']]
        candidate = dict(**meta, passed=sum(r['passed'] for r in summary.values()), attempts=512,
                         covered_k=len(covered),
                         worst_mean_bob_rate_pass=min(covered) if len(covered) == len(COUNTS) else None)
        for k in COUNTS:
            candidate[f'passed_k{k}'] = summary[k]['passed']
            candidate[f'mean_bob_rate_pass_k{k}'] = summary[k]['mean_bob_rate_pass']
        candidates.append(candidate)
    ranking, chosen = [], {}
    for kind in KINDS:
        ranked = sorted((r for r in candidates if r['kind'] == kind), key=rank_key)
        require(len(ranked) == 54, 'Need 54 candidates per architecture')
        ranking.extend(dict(rank=i, **r) for i,r in enumerate(ranked,1))
        chosen[kind] = dict(variants[ranked[0]['id']], **ranked[0])
    return ranking, chosen, by_k


def correction_table(chosen, grouped):
    """Mọi so sánh lấy đúng cùng một bộ trọng số và cùng 128 mã tình huống."""
    rows = []
    for kind, ref in chosen.items():
        for k in COUNTS:
            raw = grouped[variant(ref, 0), k]
            for d in DELTAS:
                adjusted = grouped[variant(ref,d), k]
                pairs = list(zip(raw, adjusted, strict=True))
                both = [(x[1],y[1]) for x,y in pairs if x[0] and y[0]]
                rows.append(dict(kind=kind, seed=ref['seed'], slot=ref['slot'], epoch=ref['epoch'],
                    k=k, delta=d, chosen=d==ref['delta'], **stats(adjusted),
                    gained=sum(not x[0] and y[0] for x,y in pairs),
                    lost=sum(x[0] and not y[0] for x,y in pairs), both_passed=len(both),
                    mean_change_on_both=fsum(b-a for a,b in both)/len(both) if both else None))
    return rows


def pick_models(plan, seal, read_only):
    grouped = defaultdict(list)
    for group, signature in seal['groups'].items():
        result = get_result('model', group, signature)
        for row in result['rows']:
            for vid, a in row['results'].items():
                grouped[vid,a['k']].append(score(a))
    ranks, chosen, by_k = rank_models(plan['variants'], grouped)
    total = sum(len(g) for g in grouped.values())
    require(total == 55296 and len(by_k) == 432 and len(ranks) == 108, 'Inconsistent model count')
    comparison = correction_table(chosen, grouped)
    result = signed(dict(profile=PROFILE, stage='T11', plan_sha256=plan['sha256'],
        model_results_sha256=seal['sha256'], configs=len(ranks), assessments=total,
        rank_order=plan['rank_order'], chosen=chosen, test_used=False))
    fixed(OUT/'models', {'index.json':encoded(result), 'model_ranking.csv':table(ranks),
        'model_by_k.csv':table(by_k), 'correction_by_k.csv':table(comparison)}, read_only)
    for kind, item in chosen.items():
        print(f"T11 {kind.upper()}: seed {item['seed']}, epoch {item['epoch']} ({item['slot']}), "
              f"delta {item['delta']}, passed {item['passed']}/512", flush=True)
        print('  ' + '  '.join(f"K={k}: {item[f'passed_k{k}']}/128" for k in COUNTS), flush=True)
    return result


def budget_policy(grouped, threshold):
    """Ba cách PSO ngắn dùng cùng ngân sách. Tiêu chí chọn áp dụng cho hai cách lai."""
    rows, meets = [], {n:True for n in BUDGETS}
    for k in COUNTS:
        base = stats(grouped[k,'full',FULL])
        for method, n in methods():
            r = stats(grouped[k,method,n])
            require(r['attempts'] == 96, 'Each method, K and budget must contain 96 trials')
            ref, value = base['mean_bob_rate_pass'], r['mean_bob_rate_pass']
            ratio = value/ref if ref is not None and ref > 0 and value is not None else None
            count_ok = r['passed'] >= base['passed']
            speed_ok = ratio is not None and ratio >= threshold
            valid = count_ok and speed_ok
            if method in ('gnn_pso','mlp_pso'):
                meets[n] = meets[n] and valid
            rows.append(dict(k=k, method=method, budget=n, **r,
                       full_passed=base['passed'], full_mean_bob_rate_pass=ref,
                       rate_ratio_to_full=ratio, count_ok=count_ok, rate_ok=speed_ok,
                       meets_both=valid, used_for_choice=method in ('gnn_pso','mlp_pso')))
    eligible = [n for n in BUDGETS if meets[n]]
    decision = dict(short_budget=min(eligible) if eligible else max(BUDGETS), eligible=eligible,
             criterion_met=bool(eligible), fallback=not eligible,
             rule='min budget passing both hybrids at each K, else 450 with criterion unmet',
             min_rate_fraction=threshold, per_budget={str(n):meets[n] for n in BUDGETS})
    return decision, rows
