"""Verify trial identities, PSO histories and final constraint decisions."""
from io import BytesIO
from hashlib import sha256
from math import isclose
import numpy as np

from physics_data.v2.layouts import require
from physics_update.allocations import physical_vector
from physics_update.v2.evaluator import empirical_min
from physics_update.v2.radio import calibrated
from physics_update.v2.scenario import PROFILE, P
from .design import START, PSO_METHODS, NETS, SEEDS
from .experiment import reference

FLAGS = ('simplex','mb','s','alice','ris','element','sic','public_qos','bob_outage','dep')
# Two direct outputs plus four PSO methods times three seeds give 14 trials per case.
KEYS = [(kind,None) for kind in NETS]+[(m,s) for s in SEEDS for m in PSO_METHODS]


def identity(row):
    return row['method'],row['seed']


def check_run(job, point, block, proposal, plan):
    k, lid = job['k'],job['layout_id']
    require(job['budgets']==plan['budgets'], 'Unexpected test budget')
    runs = proposal['runs']
    require([identity(r) for r in runs]==KEYS and proposal['id']==point['id'],
            'Missing or repeated prediction/PSO seed')
    direct = {r['method']:r for r in runs[:2]}
    for r in runs:
        name,seed = identity(r)
        y = physical_vector(r['allocation'],k)
        require(r['seconds']==r['seconds_pso']+r['seconds_network'] and r['seconds']>0,
                'Unexpected allocation time')
        if name in NETS:
            # Reconstruct the calibrated output from the raw
            # prediction to catch a second correction.
            expected = calibrated(r['raw'], plan['models'][name]['delta'], proposal['bounds'])
            require(r['delta']==plan['models'][name]['delta'] and np.array_equal(y,expected)
                    and r['seconds_pso']==0, 'Changed prediction or calibration')
            continue
        # A hybrid must use the matching direct output and include its measured inference time.
        parent = direct.get(START.get(name))
        require(r['network_start']==(parent['allocation'] if parent else None)
                and r['seconds_network']==(parent['seconds'] if parent else 0)
                and r['seconds_pso']>0 and r['budget']==plan['budgets'][name]
                and r['layout_id']==lid and r['k']==k and r['order']==block['order']
                and all(r[key]==v for key,v in point['case'].items())
                and r['search_samples']==10000 and r['search_entropy']==block['bank_key']
                and r['search_target']==r['xi']+P['dep_search_margin']
                and r['search_qos']==[.2]*k, 'Wrong input, start or search target')
        # Match the random stream keys across methods so comparisons use the same case and seed.
        for field,stream in (('initial_entropy','initial'),('update_entropy','pso')):
            require(r[field]==[P['root_seed'],lid,k,P['streams'][stream],seed,r['case_index']],
                    'PSO streams are not paired')
        hist = r['history']
        require(len(hist)==plan['budgets'][name]//30, 'Missing PSO history')
        prior = None
        # Once PSO finds a feasible global best, later sweeps must retain or improve its score.
        for n,step in enumerate(hist,1):
            ok = step['gbest_feasible']
            require(step['sweep']==n and step['evaluations']==30*n
                    and (prior is None or (ok and step['gbest_score']>=prior))
                    and ((step['gbest_mb'] is not None)==ok),
                    'Invalid running best or PSO history index')
            if ok:
                require(len(step['gbest_public_allocations'])==len(step['gbest_public_rates_sic'])==k,
                        'Incomplete SIC history')
                prior = step['gbest_score']
        last = hist[-1]
        require(last['gbest_feasible']==r['search_feasible']
                and last['gbest_score']==r['search_bob_rate'], 'Wrong final search state')
        if r['search_feasible']:
            require([last['gbest_mb'],*last['gbest_public_allocations'],last['gbest_s']]==r['allocation'],
                    'Final allocation differs from history')


def check_ref(ref, blob, score):
    require(blob and sha256(blob).hexdigest()==ref['sha256_npz'] and ref['allocation']==score['allocation']
            and ref['sample_count']==100000 and ref['method']=='full' and ref['seed']==101,
            'Reference data missing or changed')
    with np.load(BytesIO(blob), allow_pickle=False) as z:
        v0, v1 = z['v0_w'], z['v1_w']
    # Recover the empirical optimum directly from the stored observations at Willie.
    emp = empirical_min(v0,v1)
    require(emp['sample_count']==100000 and emp['dep_min']==ref['dep_empirical']==score['dep_empirical']
            and emp['lambda_w']==ref['threshold_empirical_w']==score['lambda_empirical_w']
            and emp['pfa']==score['pfa'] and emp['pmd']==score['pmd'],
            'Willie samples do not reproduce the empirical minimum')
    from scipy.special import gammainc, gammaincc
    # Shift the power threshold by Willie's receiver noise before evaluating the Gamma CDFs.
    x = ref['threshold_gamma_w']-ref['shift_w']
    a,b = ref['gamma']['h0'],ref['gamma']['h1']
    # The H0 upper tail is the false-alarm probability. The H1 lower tail is the
    # miss probability. Their sum gives the DEP at the saved Gamma threshold.
    val = gammaincc(a['shape'],x/a['scale_w'])+gammainc(b['shape'],x/b['scale_w'])
    require(isclose(val,score['dep_gamma'],abs_tol=1e-11) and ref['dep_gamma']==score['dep_gamma']
            and ref['threshold_gamma_w']==score['lambda_gamma_w'], 'Inconsistent Gamma curve')


def check_block(stage,job,block,plan,prior=None,blob=None):
    key = [P['root_seed'],job['layout_id'],job['k'],
           P['streams']['search' if stage=='search' else 'test'],0,0]
    require(block['stage']==stage and block['job']==job['sha256'] and block['profile']==PROFILE
            and block['group']==job['group'] and block['bank_key']==key
            and sorted(block['order'])==list(range(job['k']))
            and block['previous']==(prior['sha256'] if prior else None)
            and (prior is None or prior['order']==block['order']), 'Unpaired group')
    if stage=='search':
        for point,row in zip(job['points'],block['rows'],strict=True):
            check_run(job,point,block,row,plan)
        return
    found = False
    for point,row,source in zip(job['points'],block['rows'],prior['rows'],strict=True):
        require(point['id']==row['id']==source['id'] and [identity(a) for a in row['results']]==KEYS,
                'Assessment missing or assigned to another situation')
        for a,r in zip(row['results'],source['runs'],strict=True):
            flags=a['checks']
            # Check the exact proposed power vector and original requirements. Require
            # minimum empirical DEP >= xi, the target rate on every public stream and
            # Bob's outage <= 0.1. A trial passes only when all ten checks agree.
            require(a['allocation']==r['allocation'] and identity(a)==identity(r)
                    and a['layout_id']==job['layout_id'] and a['k']==job['k']
                    and all(a[q]==v for q,v in point['case'].items())
                    and a['order']==block['order'] and a['role']=='test'
                    and a['samples']==100000 and a['entropy']==key
                    and len(a['public_rates_sic'])==job['k'] and set(flags)==set(FLAGS)
                    and flags['dep']==(a['dep_empirical']>=a['xi'])
                    and flags['bob_outage']==(a['bob_outage']<=P['outage_bob_max'])
                    and flags['public_qos']==(min(a['public_rates_sic'])>=P['qos_public'])
                    and a['passed']==all(flags.values())
                    and a['failed']==[x for x in flags if not flags[x]]
                    and isclose(a['pfa']+a['pmd'],a['dep_empirical'],abs_tol=1.e-14),
                    'Different solution, sample stream or incorrect pass flag')
            if reference(point,job,r):
                require(not found and block['reference']['id']==point['id'],'Wrong reference')
                check_ref(block['reference'],blob,a)
                found=True
    require(found==(block['reference'] is not None)==(blob is not None),'Unexpected Willie data')

