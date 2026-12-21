"""Verify PSO starts, sample identities and physical decisions for every validation trial."""
from math import isfinite

from physics_data.v2.labels.checks import bank_key, check_assessment
from physics_data.v2.layouts import require
from physics_update.allocations import physical_vector, valid_order
from physics_update.radio import RadioState
from physics_update.v2.radio import with_power, allocation_domain, physical_checks, powers
from physics_update.v2.scenario import P, PROFILE, layout_for
from .inputs import SEEDS
from .physics import methods, read_search


def check_search(job, case, item, result, method, budget, state, domain):
    k, lid, seed = job['k'], job['layout_id'], job['seed']
    # A hybrid run must start from the matching network output for this exact case.
    start = item['initial'][method[:3]] if method in ('gnn_pso','mlp_pso') else None
    require(result['profile'] == PROFILE and result['layout_id'] == lid and result['k'] == k
            and all(result[key] == value for key, value in case.items())
            and result['seed'] == seed and result['order'] == job['order']
            and (result['method'], result['budget']) == (method, budget)
            and result['network_start'] == start and result['seconds_pso'] >= 0
            and result['search_target'] == case['xi'] + P['dep_search_margin']
            and result['search_qos'] == [P['qos_public']]*k and result['search_samples'] == 10000
            and list(result['search_entropy']) == bank_key(job, 'search'),
            'Wrong PSO setup, warm start or samples')
    # Check the random streams for initial positions and velocity updates independently.
    for name, stream in (('initial_entropy','initial'), ('update_entropy','pso')):
        require(result[name] == [7, lid, k, P['streams'][stream], seed, case['case_index']],
                'Unpaired random streams')
    y = physical_vector(result['allocation'], k)
    require(all(physical_checks(powers(state,y[-1]), y, domain).values()), 'PSO outside domain')
    history = result['history']
    # One history row summarizes a sweep over 30 particles. Each seed has its own budget.
    require(len(history)*30 == budget, 'Wrong PSO history length')
    best = None
    for sweep, r in enumerate(history, 1):
        require(r['sweep'] == sweep and r['evaluations'] == sweep*30 and
                0 <= r['current_swarm_feasible_count'] <= 30 and r['gbest_violation'] >= 0 and
                r['gbest_feasible'] == (r['gbest_violation'] == 0.) and isfinite(r['gbest_score']),
                'Invalid PSO iteration')
        if r['gbest_feasible']:
            require(best is None or r['gbest_score'] >= best, 'Best feasible rate dropped')
            best = r['gbest_score']
            require(r['gbest_dep_min'] >= result['search_target'] and r['gbest_bob_outage'] <= .1 and
                    len(r['gbest_public_rates_sic']) == k and min(r['gbest_public_rates_sic']) >= .2,
                    'Best candidate does not meet the search criteria')
        else:
            require(best is None and r['gbest_mb'] is None and r['gbest_s'] is None and
                    r['gbest_dep_min'] is None, 'Missing feasible history values must stay empty')
    last = history[-1]
    require(last['gbest_score'] == result['search_bob_rate'] and
            last['gbest_feasible'] == result['search_feasible'], 'Wrong terminal PSO score')
    if result['search_feasible']:
        require(result['allocation'] == [last['gbest_mb'], *last['gbest_public_allocations'],
                                         last['gbest_s']] and result['search_dep'] == last['gbest_dep_min'],
                'Returned solution differs from recorded best')


def check_score(job, case, role, result, allocation, state, domain):
    # Reuse the original physical checks on the saved allocation and independent sample bank.
    check_assessment(job, case, role, result, job['order'], allocation, state, domain)
    require(type(result['passed']) is bool and isfinite(result['bob_rate']) and
            result['bob_rate'] >= 0 and 0 <= result['dep_gamma'] <= 1 and
            result['gamma_minus_empirical'] == result['dep_gamma']-result['dep_empirical'],
            'Invalid empirical or Gamma metrics')


# Check all eight operating conditions against their original case IDs before aggregation.
def check_group(rt, stage, job, block):
    key = job.get('key', job['group'])
    require(block['profile'] == PROFILE and block['stage'] == stage and block['group'] == key
            and block['parent'] == job['sha256'] and len(block['rows']) == 8,
            f'Inconsistent input or output at {stage}/{key}')
    valid_order(job['order'], job['k'])
    base, layout = layout_for(rt, job['layout_id'], job['k'])
    if stage == 'search':
        require(job['seed'] == block['seed'] and job['seed'] in SEEDS, 'Wrong search seed')
    if stage == 'budget':
        require(block['search_hashes'] == job['search_hashes'], 'Changed PSO inputs')
        prior = read_search(job)
    for i, (case, item, row) in enumerate(zip(job['record']['cases'], job['rows'], block['rows'], strict=True)):
        require(item['id'] == row['id'] and case['case_index'] == i, 'Wrong scenario')
        config = with_power(base, layout, case['power_dbm'])
        state = RadioState.from_config(config, layout)
        domain = allocation_domain(config, layout)
        if stage == 'model':
            require(row['results'].keys() == item['allocations'].keys() and len(row['results']) == 108,
                    'Missing or extra model candidates')
            for vid, a in row['results'].items():
                check_score(job, case, stage, a, item['allocations'][vid], state, domain)
        elif stage == 'search':
            for trial, (method, n) in zip(row['trials'], methods(), strict=True):
                check_search(job, case, item, trial, method, n, state, domain)
        elif stage == 'budget':
            trials = [t for src in prior for t in src['rows'][i]['trials']]
            for a, trial in zip(row['results'], trials, strict=True):
                require(all(a[key] == trial[key] for key in ('method','budget','seed','search_feasible')),
                        'PSO trial identity mismatch')
                check_score(job, case, stage, a, trial['allocation'], state, domain)
        else:
            raise ValueError('Unknown validation stage')
