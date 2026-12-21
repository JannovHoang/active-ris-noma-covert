"""Đối chiếu dữ liệu T09 với cấu hình, mã bố trí, từng lượt tìm kiếm và hai phép chấm."""
import math
import numpy as np

from physics_update.allocations import physical_vector, valid_order
from physics_update.radio import RadioState
from physics_update.v2.radio import allocation_domain, physical_checks, powers, with_power
from physics_update.v2.scenario import P, PROFILE, layout_for
from physics_update.v2.search import choose_label
from ..layouts import require


def bank_key(job, role):
    return [P['root_seed'], job['layout_id'], job['k'], P['streams'][role], 0, 0]


def check_history(pso, k):
    trace = pso['history']
    require(len(trace) == 60, 'Incomplete PSO history')
    best = None
    for step, row in enumerate(trace, 1):
        require(row['sweep'] == step and row['evaluations'] == 30 * step
                and 0 <= row['current_swarm_feasible_count'] <= 30
                and row['gbest_violation'] >= 0
                and row['gbest_feasible'] == (row['gbest_violation'] == 0)
                and math.isfinite(row['gbest_score']), 'Invalid PSO history')
        if row['gbest_feasible']:
            require(best is None or row['gbest_score'] >= best, 'Feasible best got worse')
            best = row['gbest_score']
            require(len(row['gbest_public_allocations']) == k
                    and len(row['gbest_public_rates_sic']) == k
                    and row['gbest_dep_min'] >= pso['search_target']
                    and min(row['gbest_public_rates_sic']) >= P['qos_public']
                    and row['gbest_bob_outage'] <= P['outage_bob_max'], 'Invalid feasible best')
        else:
            require(best is None and row['gbest_mb'] is None and row['gbest_s'] is None
                    and row['gbest_dep_min'] is None, 'Infeasible entry presented as a solution')
    last = trace[-1]
    require(last['gbest_score'] == pso['search_bob_rate'] and
            last['gbest_feasible'] == pso['search_feasible'], 'PSO did not return its final best')
    if pso['search_feasible']:
        y = [last['gbest_mb'], *last['gbest_public_allocations'], last['gbest_s']]
        require(y == pso['allocation'] and last['gbest_dep_min'] == pso['search_dep'],
                'PSO allocation or DEP differs from final history entry')


def check_search(rt, job, case, row, order, state, domain):
    from physics_update.v2.learning import validate
    pso, graph = row['pso'], row['graph']
    i, k, lid = case['case_index'], job['k'], job['layout_id']
    require(validate(rt, graph) == k and graph['split'] == job['split']
            and graph['layout_id'] == lid and graph['case_index'] == i
            and graph['order'] == order and graph['global_raw'][0] == case['xi']
            and abs(graph['global_raw'][1] - (case['power_dbm'] - 30)/10) < 1.e-12
            and graph['physical_bounds'] == domain.array().tolist(), 'Incorrect graph')
    require(pso['profile'] == PROFILE and pso['layout_id'] == lid and pso['k'] == k
            and all(pso[key] == value for key, value in case.items())
            and pso['order'] == order and pso['seed'] == 101 and pso['budget'] == 1800
            and pso['search_samples'] == 10000 and pso['seconds_pso'] >= 0
            and pso['search_target'] == case['xi'] + .01 and pso['search_qos'] == [.2]*k
            and list(pso['search_entropy']) == bank_key(job, 'search'), 'Incorrect PSO run')
    for name, stream in [('initial_entropy','initial'), ('update_entropy','pso')]:
        require(pso[name] == [7,lid,k,P['streams'][stream],101,i], 'PSO seed or stream mismatch')
    y = physical_vector(pso['allocation'], k)
    require(all(physical_checks(powers(state, y[-1]), y, domain).values()), 'Invalid PSO domain')
    check_history(pso, k)


def check_assessment(job, case, role, a, order, allocation, state, domain):
    k = job['k']
    require(a['role'] == role and a['profile'] == PROFILE and a['k'] == k
            and a['layout_id'] == job['layout_id'] and a['order'] == order
            and a['samples'] == 100000 and list(a['entropy']) == bank_key(job, role)
            and a['allocation'] == allocation and all(a[x] == y for x,y in case.items()),
            'Assessment does not use the fixed solution, SIC order or independent samples')
    y = physical_vector(allocation, k)
    p = powers(state, y[-1])
    require(p == a['power'] and len(a['public_rates_sic']) == k
            and 0 <= a['bob_outage'] <= 1 and 0 <= a['dep_empirical'] <= 1
            and abs(a['pfa'] + a['pmd'] - a['dep_empirical']) < 1.e-12,
            'Invalid empirical DEP, power, QoS or outage')
    # Các hệ số SIC dùng đúng thứ tự đã lưu khi tìm kiếm. Tốc độ công khai theo thứ tự SIC.
    t = np.expm1(np.log(2.) * P['target_public'])
    tb = np.expm1(np.log(2.) * P['target_bob'])
    mp = y[1:-1][order]
    sic = (y[0] > tb*state.kappa2 and all(
        mp[j] > t*(y[0]+mp[j+1:].sum()+state.kappa2) for j in range(k)))
    checks = dict(physical_checks(p,y,domain), sic=bool(sic),
                  public_qos=min(a['public_rates_sic']) >= .2,
                  bob_outage=a['bob_outage'] <= .1, dep=a['dep_empirical'] >= case['xi'])
    require(a['checks'] == checks and a['passed'] == all(checks.values()) and
            a['failed'] == [name for name, ok in checks.items() if not ok],
            'Wrong physical decision at the original targets')


def validate_block(rt, role, job, block, previous=None):
    k, lid = job['k'], job['layout_id']
    require(block['role'] == role and block['profile'] == PROFILE
            and all(block[key] == job[key] for key in ('group','split','layout_id','k'))
            and block['samples'] == P['samples'][role]
            and list(block['entropy']) == bank_key(job,role)
            and len(block['rows']) == 8, 'Wrong T09 group or fading samples')
    order = valid_order(block['order'], k).tolist()
    rank = block['rank']
    require(rank['bob_strongest'] == (rank['bob_gain'] > rank['max_public_gain']),
            'Incorrect mean channel comparison')
    if previous is not None:
        require(order == previous['order'] and list(previous['entropy']) != list(block['entropy']),
                'SIC order changed or a channel stream was reused')
    base, layout = layout_for(rt, lid, k)
    for i, (case, row) in enumerate(zip(job['record']['cases'], block['rows'], strict=True)):
        require(row['case_index'] == case['case_index'] == i, 'Incorrect operating pair')
        c = with_power(base, layout, case['power_dbm'])
        state = RadioState.from_config(c, layout)
        domain = allocation_domain(c, layout)
        if role == 'search':
            check_search(rt, job, case, row, order, state, domain)
            continue
        old = previous['rows'][i]
        a = row['assessment']
        if role == 'selection':
            y = old['pso']['allocation']
            label, reason = choose_label(old['pso'], a)
            require(row['label'] == label and row['missing_reason'] == reason,
                    'Chosen label differs from the selection rule')
        else:
            y = old['label']
            require('label' not in row, 'The audit cannot change a label')
            if y is None:
                require(a is None, 'Audited a missing label')
                continue
        check_assessment(job, case, role, a, order, y, state, domain)
        require(a['rank'] == rank, 'Assessment from a different fading bank')
