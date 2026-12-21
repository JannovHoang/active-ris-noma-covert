"""Report rates per controlled case and count successes by K on the sampled cases."""
from collections import defaultdict
from math import fsum
from statistics import stdev
import json

from physics_data.v2.layouts import require
from physics_data.v2.labels.protocol import fixed
from physics_data.v2.storage import signed, encoded, table
from physics_update.v2.scenario import PROFILE
from .checks import FLAGS
from .design import OUT, METHODS, COUNTS, PSO_METHODS, SEEDS
from .experiment import load_group


def avg(values):
    values=list(values)
    return fsum(values)/len(values) if values else None


def vector(values):
    return json.dumps(values,separators=(',',':'),allow_nan=False)


def flatten(info, run, score, workers):
    y=score['allocation']
    rates=score['public_rates_sic']
    # Rates arrive in SIC decoding order. Map them back to receiver IDs before writing columns.
    by_id={j:rates[i] for i,j in enumerate(score['order'])}
    r=dict(**info,method=run['method'],seed=run['seed'],budget=run.get('budget',0),
           search_feasible=run.get('search_feasible'),passed=score['passed'],
           failed='|'.join(score['failed']),bob_rate_raw=score['bob_rate'],
           mb=y[0],s=y[-1],min_public_rate=min(rates),bob_outage=score['bob_outage'],
           dep_empirical=score['dep_empirical'],dep_gamma=score['dep_gamma'],
           lambda_empirical_w=score['lambda_empirical_w'],lambda_gamma_w=score['lambda_gamma_w'],
           pfa=score['pfa'],pmd=score['pmd'],**score['power'],
           order_user_ids=vector([v+1 for v in score['order']]),
           network_ms=run['seconds_network']*1000,pso_ms=run['seconds_pso']*1000,
           allocation_ms=run['seconds']*1000,audit_ms=score['seconds_audit']*1000,
           workers=workers,test_channel_key=vector(score['entropy']))
    r.update({'ok_'+key:score['checks'][key] for key in FLAGS})
    # Use six public-user columns so K=2 and K=6 rows can share a CSV schema.
    for j in range(6):
        r[f'm_{j+1}']=y[j+1] if j<score['k'] else None
        r[f'r_c{j+1}']=by_id.get(j)
    return r


def within_case(info, method, rows):
    # Group only trials of one method in one case. Direct inference contributes
    # one trial. PSO contributes three trials with seeds 101, 202 and 303.
    require(len(rows)==(3 if method in PSO_METHODS else 1)
            and all(r['method']==method and all(r[x]==v for x,v in info.items()) for r in rows)
            and [r['seed'] for r in rows]==(SEEDS if method in PSO_METHODS else [None]),
            'Mixed seeds, methods or situations')
    # Average the passing trials for this case. Keep the number of passes alongside the rate.
    # For example, two passes use two rates. With no passes, leave the rate empty.
    good=[r for r in rows if r['passed']]
    rates=[r['bob_rate_raw'] for r in good]
    return dict(**info,method=method,attempts=len(rows),passed=len(good),
        passed_seeds='|'.join(str(r['seed']) for r in good if r['seed'] is not None),
        bob_rate=avg(rates),bob_rate_std=stdev(rates) if len(rates)>1 else None,
        dep_min=avg(r['dep_empirical'] for r in good),mb=avg(r['mb'] for r in good),
        s=avg(r['s'] for r in good),min_public_rate=avg(r['min_public_rate'] for r in good),
        mean_allocation_ms=avg(r['allocation_ms'] for r in rows))


# For the 320 sampled cases at each K, aggregate pass counts, failures and allocation time.
# Cases can have different layouts and targets, so this table omits a pooled Bob rate.
def pooled_status(k,method,rows,expected_cases):
    require(len({r['id'] for r in rows})==expected_cases
            and len(rows)==expected_cases*(3 if method in PSO_METHODS else 1)
            and all(r['part']=='sampled' and r['method']==method and r['k']==k for r in rows),
            'Missing or mixed sampled test results')
    n=len(rows)
    passed=sum(r['passed'] for r in rows)
    # Count a failed trial once in the total. It can contribute to several violation categories.
    return dict(k=k,method=method,cases=expected_cases,attempts=n,passed=passed,failed=n-passed,
        pass_percent=100*passed/n,mean_allocation_ms=avg(r['allocation_ms'] for r in rows),
        **{'violations_'+f:sum(not r['ok_'+f] for r in rows) for f in FLAGS})


def history(info,run):
    # Show the best feasible search score up to each sweep, without filtering on the later audit.
    for step in run['history']:
        yield dict(**info,method=run['method'],seed=run['seed'],budget=run['budget'],
            sweep=step['sweep'],evaluations=step['evaluations'],feasible=step['gbest_feasible'],
            best_search_rate=step['gbest_score'] if step['gbest_feasible'] else None,
            violation=step['gbest_violation'],mb=step['gbest_mb'],s=step['gbest_s'],
            public=vector(step['gbest_public_allocations']),dep_gamma=step['gbest_dep_min'],
            lambda_gamma_w=step['gbest_lambda_opt_w'],bob_outage=step['gbest_bob_outage'],
            order_user_ids=vector([j+1 for j in run['order']]),
            rates_in_sic_order=vector(step['gbest_public_rates_sic']))


def finish(plan,design,jobs,search,audit,read_only):
    print('T13: verifying each record and building the report ...',flush=True)
    trials={'controlled':[],'sampled':[]}
    grouped=defaultdict(list)
    points,steps,refs=[],[],[]
    records=design['records']
    accepted=[r for r in records if r['accepted']]
    totals={key:dict(cases=0,pso_runs=0,evaluations=0,history_rows=0,assessments=0)
            for key in trials}
    for job in jobs:
        group=job['group']
        first=load_group('search',job,search['groups'][group])
        final=load_group('audit',job,audit['groups'][group])
        # Each audit group must refer to the exact saved search group it assessed.
        require(final['previous']==first['sha256'],'Mismatch between search and audit')
        if final['reference']:
            refs.append(dict(**final['reference'],path=f'audit/{group}/willie.npz'))
        for p,t,u in zip(job['points'],first['rows'],final['rows'],strict=True):
            part=p['part']
            info=dict(part=part,id=p['id'],layout_id=job['layout_id'],k=job['k'],
                      **p['case'],search_key=vector(first['bank_key']))
            cnt=totals[part]
            cnt['cases']+=1
            local=defaultdict(list)
            for r,a in zip(t['runs'],u['results'],strict=True):
                row=flatten(info,r,a,first['workers'])
                trials[part].append(row)
                cnt['assessments']+=1
                if part=='controlled':
                    local[r['method']].append(row)
                else:
                    grouped[job['k'],r['method']].append(row)
                if r['method'] in PSO_METHODS:
                    cnt['pso_runs']+=1
                    cnt['evaluations']+=r['budget']
                    cnt['history_rows']+=len(r['history'])
                    if part=='controlled':
                        steps.extend(history(info,r))
            if part=='controlled':
                points.extend(within_case(info,m,local[m]) for m in METHODS)
    # With a short budget B, the four PSO methods use 3 * (1800 + 3*B) evaluations per case.
    # The direct predictions count toward the 14 assessments but do not run a swarm.
    per_case = len(SEEDS)*sum(plan['budgets'].values())
    history_per_case = per_case//30
    for part,n in plan['sample_sizes'].items():
        require(totals[part]==dict(cases=n,pso_runs=n*12,evaluations=n*per_case,
                history_rows=n*history_per_case,assessments=n*14), f'Wrong total for {part}')
    # The 19 controlled cases times six methods produce 114 summary rows.
    require(len(points)==114 and len(steps)==plan['sample_sizes']['controlled']*history_per_case and len(refs)==1,
            'Missing point, sweep or detector data')
    summary_rows=[pooled_status(k,m,grouped[k,m],len(accepted)*8) for k in COUNTS for m in METHODS]
    require(len(summary_rows)==30 and sum(a['attempts'] for a in summary_rows)==len(trials['sampled']),
            'Inconsistent per-K test counts')
    workers=sorted({r['workers'] for r in trials['sampled']})
    info=signed(dict(profile=PROFILE,stage='T13',protocol=plan['sha256'],design=design['sha256'],
        search=search['sha256'],audit=audit['sha256'],layouts_screened=len(records),
        layouts_accepted=len(accepted),controlled_layout=accepted[0]['layout_id'],
        selected=plan['models'],seeds=SEEDS,budgets=plan['budgets'],workers=workers,totals=totals,
        assessments=sum(a['assessments'] for a in totals.values()),
        history_rows=sum(a['history_rows'] for a in totals.values()),
        evaluations=sum(a['evaluations'] for a in totals.values()),
        detector=refs[0],sampled_by_k=summary_rows,rate_unit='bit/s/Hz',
        rate_scope='controlled: within each case and method, passed only. Raw trials kept for traceability.',
        timing='network preprocessing + forward + calibration where used, plus PSO where used, all attempts'))
    files={'summary.json':encoded(info),'controlled_trials.csv':table(trials['controlled']),
           'controlled_points.csv':table(points),'controlled_history.csv':table(steps),
           'sampled_trials.csv':table(trials['sampled']),'sampled_by_k.csv':table(summary_rows)}
    fixed(OUT/'report',files,read_only)
    for part,b in totals.items():
        print(f"{part}: {b['cases']} cases, {b['assessments']} assessments, "
              f"{b['history_rows']} PSO history rows")
    print(f"Total: {info['assessments']} assessments, {info['evaluations']} PSO evaluations. "
          "No pooled rate across cases.")
    if len(workers)>1:
        print('Note: more than one worker count was used. Check timing conditions.')
    print(OUT/'report'/'summary.json')

