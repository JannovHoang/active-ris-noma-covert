"""Đối chiếu dữ liệu T13 theo tình huống, phương pháp và seed trước khi vẽ."""
from collections import defaultdict, Counter
from statistics import stdev
from math import isclose, fsum, isfinite
from types import SimpleNamespace
import csv
import hashlib
import json
import numpy as np
from scipy.special import gammainc, gammaincc, gammaincinv

METHODS = ('full','short','gnn','mlp','gnn_pso','mlp_pso')
PSO = ('full','short','gnn_pso','mlp_pso')
SEEDS = ('101','202','303')
KS = (2,3,4,5,6)
XIS = (.75,.8,.85,.9,.95)
POWERS = (30,32,34,35,36,38,40)
FLAGS = ('simplex','mb','s','alice','ris','element','sic','public_qos','bob_outage','dep')
POINTS = {(k,35,x) for x in XIS for k in (2,6)} | {(2,p,.85) for p in POWERS} | {(k,35,.85) for k in KS}
EXPECTED = {(m,s) for m in METHODS for s in (SEEDS if m in PSO else ('',))}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def num(raw):
    v = float(raw)
    check(isfinite(v), 'Nonfinite input')
    return v


def same(x, y):
    return isclose(num(x), num(y), rel_tol=1.e-11, abs_tol=2.e-13)


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def signed(path, expected=None):
    d = json.loads(path.read_text(encoding='utf-8-sig'))
    tag = d.pop('sha256')
    signature = hashlib.sha256(json.dumps(d, sort_keys=True, separators=(',',':')).encode()).hexdigest()
    check(tag == signature and (expected is None or tag == expected), f'Changed or mixed T13 record: {path}')
    return dict(d, sha256=tag)


def official(info, plan):
    check('QA' not in plan and info['layouts_accepted']==40 and info['controlled_layout']>=50000,
          'Expected the 40 accepted T13 layouts, not a pilot run')
    check((info['assessments'],info['evaluations'],info['history_rows'])==(22666,10928250,364275),
          'Incorrect T13 totals')
    for method, tag in [('gnn',(17,200,.01)), ('mlp',(27,165,.01))]:
        m = info['selected'][method]
        check((m['seed'],m['epoch'],m['delta'])==tag,'Different model from the agreed T11 selection: '+method)


def key(r):
    return int(r['k']),num(r['power_dbm']),num(r['xi'])


def read_inputs(base):
    report = base/'report'
    info = signed(report/'summary.json')
    plan = signed(base/'protocol'/'manifest.json',info['protocol'])
    design = signed(base/'design'/'layouts.json',info['design'])
    check(info['stage']==plan['stage']=='T13' and design['protocol']==plan['sha256']
          and plan['models']==info['selected'] and plan['methods']==list(METHODS)
          and info['budgets']==dict(full=1800,short=150,gnn_pso=150,mlp_pso=150)
          and info['seeds']==[101,202,303] and info['rate_unit']=='bit/s/Hz', 'Unexpected T13 configuration')
    official(info,plan)
    cfg = plan['settings']
    check(cfg['samples']['test']==100000 and cfg['qos_public']==.2 and cfg['outage_bob_max']==.1
          and cfg['dep_search_margin']==.01 and cfg['qos_search_margin']==0
          and [cfg[x] for x in ('alice_max_w','ris_max_w','rho2_max')]==[10,1,1000], 'Different constraints')
    layout = {r['layout_id']: r for r in design['records'] if r['accepted']}
    n = len(layout)
    first = info['controlled_layout']
    check(n==info['layouts_accepted'] and next(iter(layout))==first, 'Wrong controlled layout')
    for scope, count in [('controlled',19),('sampled',40*n)]:
        check(info['totals'][scope]==dict(cases=count,pso_runs=count*12,assessments=count*14,
              evaluations=count*6750,history_rows=count*225),'Incomplete T13 scope: '+scope)
    data = SimpleNamespace(info=info,cfg=cfg,layout=layout[first],plan=plan,base=base,
                           points={},trials={},by_k={},convergence=[])
    raw = defaultdict(list)
    totals = defaultdict(list)
    seen = defaultdict(set)
    identities = {}
    users = {}
    for part in ('controlled','sampled'):
        manifest = {}
        for lid,rec in layout.items():
            if part=='controlled' and lid!=first:
                continue
            for k in KS:
                cases = plan['grid'][str(k)] if part=='controlled' else rec['cases']
                for c in cases:
                    i = c['case_index']
                    uid = f'{part}_l{lid:06d}_k{k}_c{i:02d}'
                    manifest[uid] = (lid,k,i,c['power_dbm'],c['xi'])
        check(len(manifest)==info['totals'][part]['cases'], 'Missing layout or case')
        for r in csv_rows(report/(part+'_trials.csv')):
            uid = r['id']
            m,seed = r['method'],r['seed']
            k,p,x = key(r)
            lid,ci = int(r['layout_id']),int(r['case_index'])
            check(r['part']==part and manifest.get(uid)==(lid,k,ci,p,x) and (m,seed) in EXPECTED
                  and (m,seed) not in seen[uid], 'Invalid or repeated trial: '+uid)
            seen[uid].add((m,seed))
            for field,stream in [('search_key','search'),('test_channel_key','test')]:
                check(json.loads(r[field])==[cfg['root_seed'],lid,k,cfg['streams'][stream],0,0],
                      'Incorrect channel stream: '+uid)
            order = json.loads(r['order_user_ids'])
            check(sorted(order)==list(range(1,k+1)) and users.setdefault((lid,k),order)==order,
                  'SIC identity mismatch: '+uid)
            check(int(r['budget'])==info['budgets'].get(m,0) and
                  r['search_feasible'] in (('True','False') if m in PSO else ('',)), 'Invalid search budget')
            check(r['passed'] in ('True','False') and all(r['ok_'+a] in ('True','False') for a in FLAGS),
                  'Missing final decision')
            fail = [a for a in FLAGS if r['ok_'+a]=='False']
            check((r['passed']=='True')==(not fail) and sorted(r['failed'].split('|') if r['failed'] else [])==sorted(fail), 'Changed failure flags')
            check(same(r['allocation_ms'],num(r['network_ms'])+num(r['pso_ms'])) and num(r['allocation_ms'])>0,
                  'Unexpected allocation time')
            if part=='sampled':
                totals[k,m].append((r['passed']=='True',num(r['allocation_ms']),fail,r['search_feasible']=='False'))
                continue
            check(same(num(r['mb'])+fsum(num(r[f'm_{i}']) for i in range(1,k+1)),1)
                  and same(r['min_public_rate'],min(num(r[f'r_c{i}']) for i in range(1,k+1)))
                  and same(num(r['pfa'])+num(r['pmd']),r['dep_empirical']), 'Invalid allocation: '+uid)
            check((num(r['dep_empirical'])>=x)==(r['ok_dep']=='True')
                  and (num(r['min_public_rate'])>=.2)==(r['ok_public_qos']=='True')
                  and (num(r['bob_outage'])<=.1)==(r['ok_bob_outage']=='True'), 'Modified T13 decision: '+uid)
            check(identities.setdefault((k,p,x),uid)==uid,'Repeated controlled input')
            raw[uid,m].append(r)
            data.trials[k,p,x,m,seed] = r
        check(all(seen[uid]==EXPECTED for uid in manifest),'Missing trials in '+part)
    check(set(identities)==POINTS and len(data.trials)==266, 'Controlled grid differs from the 19 agreed cases')
    for r in csv_rows(report/'controlled_points.csv'):
        k,p,x = key(r)
        m = r['method']
        uid = identities[k,p,x]
        rows = raw[uid,m]
        good = [a for a in rows if a['passed']=='True']
        n_ok = len(good)
        check(m in METHODS and r['id']==uid and (k,p,x,m) not in data.points and
              int(r['attempts'])==len(rows) and int(r['passed'])==n_ok and
              r['passed_seeds']=='|'.join(str(s) for s in SEEDS if any(a['seed']==s for a in good)),
              'Wrong method, count or seed: '+uid)
        for field,src in [('bob_rate','bob_rate_raw'),('dep_min','dep_empirical'),('mb','mb'),('s','s'),
                          ('min_public_rate','min_public_rate')]:
            check((same(r[field],fsum(num(a[src]) for a in good)/n_ok) if good else r[field]==''),
                  'Unexpected value for '+field+' in '+uid)
        check((same(r['bob_rate_std'],stdev(num(a['bob_rate_raw']) for a in good))
               if n_ok>1 else r['bob_rate_std']==''), 'Unexpected rate standard deviation')
        data.points[k,p,x,m] = r
    check(len(data.points)==114, 'Expected 114 per-case rows')
    summary = {(r['k'],r['method']):r for r in info['sampled_by_k']}
    for r in csv_rows(report/'sampled_by_k.csv'):
        k,m = int(r['k']),r['method']
        a = totals[k,m]
        entry = summary[k,m]
        check(set(r)==set(entry) and all(same(r[key],v) for key,v in entry.items() if key!='method')
              and (k,m) not in data.by_k, 'Summary mismatch')
        good = sum(t[0] for t in a)
        counts = Counter(f for _,_,reasons,_ in a for f in reasons)
        check(entry['cases']==n*8 and entry['attempts']==len(a) and entry['passed']==good
              and entry['failed']==len(a)-good and same(entry['pass_percent'],100*good/len(a))
              and same(entry['mean_allocation_ms'],fsum(t[1] for t in a)/len(a))
              and all(entry['violations_'+c]==counts[c] for c in FLAGS), 'Invalid sampled summary')
        data.by_k[k,m] = dict(entry,search_missing=sum(t[3] for t in a) if m in PSO else None)
    check(len(data.by_k)==30, 'Missing sampled K/method')
    read_history(data,identities)
    detector(data)
    return data


def read_history(data,identities):
    # Dùng từng seed tại từng vòng, không lọc theo kiểm định cuối.
    h = defaultdict(dict)
    for r in csv_rows(data.base/'report'/'controlled_history.csv'):
        k,p,x = key(r)
        m,s,t = r['method'],r['seed'],int(r['sweep'])
        trial = data.trials[k,p,x,m,s]
        path = h[k,p,x,m,s]
        check(r['id']==identities[k,p,x] and r['search_key']==trial['search_key']
              and m in PSO and r['feasible'] in ('False','True')
              and t not in path and int(r['evaluations'])==30*t, 'Bad sweep or duplicate seed')
        good = r['feasible']=='True'
        if good and 30*t==data.info['budgets'][m]:
            check(same(trial['s'],r['s']) and same(trial['mb'],r['mb'])
                  and json.loads(r['public'])==[num(trial[f'm_{i}']) for i in range(1,k+1)],
                  'Final feasible allocation differs from the stored search history')
        check(good==(r['best_search_rate']!=''),'Missing search value')
        path[t] = num(r['best_search_rate']) if good else None
    check(len(h)==228 and sum(map(len,h.values()))==4275, 'Incomplete search history')
    for tag,path in h.items():
        stop = data.info['budgets'][tag[3]]//30
        check(set(path)==set(range(1,stop+1)) and
              (path[stop] is not None)==(data.trials[tag]['search_feasible']=='True'), 'Sweep grid mismatch')
        for i in range(2,stop+1):
            check(path[i-1] is None or (path[i] is not None and path[i]>=path[i-1]), 'Decreasing best score')
    for k in (2,6):
        for m in PSO:
            for t in range(1,data.info['budgets'][m]//30+1):
                good = {s:h[k,35,.85,m,s][t] for s in SEEDS if h[k,35,.85,m,s][t] is not None}
                data.convergence.append(dict(k=k, power_dbm=35, xi=.85,method=m,sweep=t,evaluations=30*t,
                    feasible_seeds=len(good),seed_ids='|'.join(good),
                    best_search_rate=fsum(good.values())/len(good) if good else None))


def detector(data):
    d = data.info['detector']
    r = data.trials[2,35,.85,'full','101']
    alloc = [num(r[k]) for k in ('mb','m_1','m_2','s')]
    check(d['id']==r['id'] and d['seed']==101 and d['method']=='full' and d['allocation']==alloc
          and d['sample_count']==100000 and d['path']==f"audit/l{data.info['controlled_layout']:06d}_k2/willie.npz",
          'Incorrect Willie reference')
    path = data.base/d['path']
    check(hashlib.sha256(path.read_bytes()).hexdigest()==d['sha256_npz'],'Mismatched Willie observations')
    with np.load(path,allow_pickle=False) as z:
        v0,v1 = (np.sort(z[k]) for k in ('v0_w','v1_w'))
    check(v0.shape==v1.shape==(100000,) and np.isfinite(v1).all() and np.all(v1>=v0) and np.all(v0>0),
          'Invalid Willie observations')
    # Ngưỡng lấy theo W. Dùng dấu > ở H0 và <= ở H1, kể cả khi có mẫu trùng.
    shift = d['shift_w']
    fits = [d['gamma'][key] for key in ('h0','h1')]
    te,tg = d['threshold_empirical_w'],d['threshold_gamma_w']
    check(min(te,tg)>0 and same(te,r['lambda_empirical_w']) and same(tg,r['lambda_gamma_w']),
          'Inconsistent thresholds')
    knots = np.unique(np.r_[v0,v1,te,tg])
    total = len(v0)-np.searchsorted(v0,knots,side='right')+np.searchsorted(v1,knots,side='right')
    check(same(total.min()/len(v0),d['dep_empirical']) and same(d['dep_empirical'],r['dep_empirical']),
          'Empirical minimum is inconsistent')
    lo = min(shift + fits[0]['scale_w']*gammaincinv(fits[0]['shape'],.002),min(te,tg)/2)
    hi = max(shift + fits[1]['scale_w']*gammaincinv(fits[1]['shape'],.998),max(te,tg)*2)
    dbm = lambda w:10*np.log10(1000*w)
    # Lưới chỉ dùng để vẽ, lấy cả hai cực tiểu đã lưu tại T13.
    w = np.unique(np.r_[np.geomspace(lo,hi,1800),te,tg])
    a,b = fits
    fa = gammaincc(a['shape'],np.maximum(w-shift,0)/a['scale_w'])
    md = gammainc(b['shape'],np.maximum(w-shift,0)/b['scale_w'])
    ef = (len(v0)-np.searchsorted(v0,w,side='right'))/len(v0)
    em = np.searchsorted(v1,w,side='right')/len(v1)
    ge,ee = fa+md,ef+em
    check(same(ge[w==tg][0],d['dep_gamma']) and same(ee[w==te][0],d['dep_empirical'])
          and same(d['dep_gamma'],r['dep_gamma']) and min(ge)>=d['dep_gamma']-1.e-10
          and same(ef[w==te][0],r['pfa']) and same(em[w==te][0],r['pmd']), 'Could not reproduce minima')
    data.curve=dict(lambda_w=w,lambda_dbm=dbm(w),pfa_gamma=fa,pmd_gamma=md,dep_gamma=ge,
                    pfa_empirical=ef,pmd_empirical=em,dep_empirical=ee,
                    optimum_empirical=(w==te),optimum_gamma=(w==tg))
