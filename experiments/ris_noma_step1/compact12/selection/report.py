"""Store the validation decisions needed to load both networks in T12 and T13."""
from collections import defaultdict
from physics_data.v2.labels.protocol import fixed
from physics_data.v2.layouts import COUNTS, require
from physics_data.v2.storage import encoded, signed, table, verified
from physics_update.v2.scenario import P, PROFILE
from .inputs import OUT, TRAIN, FULL, KINDS, BUDGETS
from .physics import get_result
from .choices import budget_policy, score


def example_series(result):
    # Use a predetermined example for the full PSO convergence figure, regardless of the outcome.
    require(result['method'] == 'full' and result['case_index'] == 0 and result['seed'] == 101
            and result['k'] == 5 and result['budget'] == 1800, 'Unexpected H4 example')
    rows = []
    for rec in result['history']:
        ok = rec['gbest_feasible']
        item = dict(layout_id=result['layout_id'], k=5, case_index=0, seed=101,
            power_dbm=result['power_dbm'], xi=result['xi'], search_target=result['search_target'],
            sweep=rec['sweep'], evaluations=rec['evaluations'], gbest_feasible=ok,
            bob_rate_bit_s_hz=rec['gbest_score'] if ok else None, mb=rec['gbest_mb'],
            s=rec['gbest_s'], dep_gamma_min=rec['gbest_dep_min'],
            lambda_opt_w=rec['gbest_lambda_opt_w'], bob_outage=rec['gbest_bob_outage'])
        # Allocation shares use the original user IDs. Public rates follow the SIC decoding order.
        for j, user in enumerate(result['order']):
            item[f'm_public_{user+1}'] = rec['gbest_public_allocations'][user] if ok else None
            item[f'sic_stage_{j+1}_user'] = user+1
            item[f'sic_stage_{j+1}_rate_bit_s_hz'] = rec['gbest_public_rates_sic'][j] if ok else None
        rows.append(item)
    return rows


def budget_report(plan, seal):
    grouped, trials, identities = defaultdict(list), [], set()
    for group, signature in seal['groups'].items():
        block = get_result('budget', group, signature)
        for row in block['rows']:
            for a in row['results']:
                k, method, n = a['k'], a['method'], a['budget']
                # A case, seed, method and evaluation budget identify one unique trial.
                identity = (row['id'], a['seed'], method, n)
                require(identity not in identities, 'Duplicate PSO trial')
                identities.add(identity)
                grouped[k,method,n].append(score(a))
                trials.append(dict(id=row['id'], k=k, method=method, budget=n, seed=a['seed'],
                    layout_id=a['layout_id'], case_index=a['case_index'], power_dbm=a['power_dbm'],
                    xi=a['xi'], search_feasible=a['search_feasible'], passed=a['passed'],
                    failed='|'.join(a['failed']), bob_rate=a['bob_rate'], bob_outage=a['bob_outage'],
                    min_public_rate=min(a['public_rates_sic']), dep_empirical=a['dep_empirical'],
                    dep_gamma=a['dep_gamma'], gamma_minus_empirical=a['gamma_minus_empirical'],
                    lambda_empirical_w=a['lambda_empirical_w'], mb=a['allocation'][0],
                    s=a['allocation'][-1]))
    decision, rows = budget_policy(grouped, plan['min_rate_fraction'])
    # There are 128 validation cases for the budget study. Each uses 3 seeds
    # and 10 choices consisting of full PSO and 3 short methods at 3 budgets.
    require(len(rows) == 40 and len(trials) == 3840 and sum(t['budget'] for t in trials) == 1728000,
            'Incomplete PSO budget study')
    return decision, rows, trials


def finish(plan, models, ss, bs, read_only):
    from .figure import export_figure
    choice, rows, trials = budget_report(plan, bs)
    first = plan['budget_layout_ids'][0]
    example_key = f'l{first:06d}_k5_s101'
    ex = get_result('search',example_key,ss['groups'][example_key])
    sample = example_series(ex['rows'][0]['trials'][0])
    # Keep the original T10 checkpoint metadata separate from the T11 ranking information.
    training = verified(TRAIN / 'report' / 'summary.json')
    refs = {r['path']:r for r in training['checkpoints']}
    locked = {kind:dict(checkpoint=refs[c['path']], delta=c['delta'], id=c['id'],
                       passed=c['passed'], by_k={str(k):dict(passed=c[f'passed_k{k}'], attempts=128,
                       mean_bob_rate_pass=c[f'mean_bob_rate_pass_k{k}']) for k in COUNTS})
                       for kind,c in models['chosen'].items()}
    info = signed(dict(profile=PROFILE, stage='T11', schema='ris_noma_12_selection_report_v1',
        plan_sha256=plan['sha256'], training_sha256=training['plan_sha256'],
        training_report_sha256=training['sha256'], normalizer_sha256=plan['normalizer_sha256'],
        models_sha256=models['sha256'], search_sha256=ss['sha256'], budget_sha256=bs['sha256'],
        split='validation', test_used=False, validation_inputs=512, missing_labels=plan['n_unlabeled'],
        configurations=108, model_assessments=models['assessments'], selected=locked,
        budget_layout_ids=plan['budget_layout_ids'], pso_seeds=P['evaluation_seeds'],
        pso_runs=len(trials), objective_evaluations=sum(t['budget'] for t in trials),
        history_rows=sum(t['budget']//30 for t in trials), budget_assessments=len(trials),
        dep_search_margin=P['dep_search_margin'], qos_search_margin=P['qos_search_margin'],
        short_sweeps=choice['short_budget']//30, full_budget=FULL, **choice))
    fixed(OUT/'report', {'summary.json':encoded(info), 'budget_by_k.csv':table(rows),
          'budget_trials.csv':table(trials), 'H4_full_pso.csv':table(sample)}, read_only)
    export_figure(info, sample, read_only)
    print('Model assessments: 55296. PSO runs: 3840. PSO evaluations: 1728000.')
    for n in BUDGETS:
        missed = [f"{r['method']} K={r['k']}" for r in rows
                  if r['budget']==n and r['used_for_choice'] and not r['meets_both']]
        print(f"  Budget {n}: " + ('unmet for '+', '.join(missed) if missed else 'met for both hybrids at every K'))
    for kind, model in locked.items():
        ref = model['checkpoint']
        print(f"Selected {kind.upper()}: seed {ref['seed']}, epoch {ref['epoch']}, "
              f"delta {model['delta']}, passed {model['passed']}/512")
    print(f"Short PSO: {info['short_budget']} evaluations ({info['short_sweeps']} sweeps). "
          f"Criterion met: {info['criterion_met']}")
    # Make a fallback visible so the largest budget is never reported as meeting a failed test.
    if info['fallback']:
        print('FALLBACK: no budget met both the pass count and 98% rate criteria at every K.')


def load_selection(rt):
    """Restore the T11 choices without repeating the ranking or inspecting test results."""
    from compact12.train.report import load_checkpoint
    from physics_update.graph import profile_signature
    from physics_update.runtime import read_json
    info = verified(OUT/'report'/'summary.json')
    t10 = verified(TRAIN/'plan'/'manifest.json')
    summary = verified(TRAIN/'report'/'summary.json')
    norm = read_json(TRAIN/'plan'/'normalizer.json')
    # Verify that the saved normalizer, weight references and search records belong together.
    require(info['stage'] == 'T11' and not info['test_used'] and info['split'] == 'validation'
            and info['training_sha256'] == t10['sha256']
            and info['training_report_sha256'] == summary['sha256']
            and info['normalizer_sha256'] == profile_signature(norm)
            and info['plan_sha256'] == verified(OUT/'proposals'/'manifest.json')['sha256']
            and info['models_sha256'] == verified(OUT/'models'/'index.json')['sha256']
            and info['search_sha256'] == verified(OUT/'search'/'lock'/'index.json')['sha256']
            and info['budget_sha256'] == verified(OUT/'budget'/'lock'/'index.json')['sha256']
            and info['short_budget'] in BUDGETS, 'Selection belongs to a different training run')
    nets = {}
    for kind in KINDS:
        ref = info['selected'][kind]['checkpoint']
        require(ref['kind'] == kind and ref in summary['checkpoints'], 'Missing selected checkpoint')
        nets[kind] = load_checkpoint(rt, t10, ref)
    return info, norm, nets
