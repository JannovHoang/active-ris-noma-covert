"""Compare omitted-covariance and full-variance Gamma on fixed development proposals.

Reads saved 7h development records, regenerates each original independent audit
bank, and keeps the archived empirical DEP and its confidence lower bound. One
empirical DEP per bank and every baseline Gamma value are reproduced to verify
compatibility. No final test, training, PSO, allocation repair, or source edits.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import csv

# Khong sinh __pycache__ khi nap ma nguon goc trong source_snapshot.
sys.dont_write_bytecode=True
import numpy as np
import scipy

SCHEMA='covariance_development_audit_v1'
# Dung sai chi de kiem tra tai lap, khong phai bien an toan cua rang buoc DEP.
GAMMA_REPRO_TOL=5e-10
EMPIRICAL_REPRO_TOL=1e-10


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Ghi file tam roi thay the de tranh de lai JSON dang do neu bi ngat.
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
def write_csv(path,rows):
    if not rows:return
    # UTF-8 co BOM giup Excel tren Windows doc dung noi dung bang.
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def inventory(root):
    # Luu bam noi dung tung file de doi chieu dau vao truoc va sau khi chay.
    return {str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}


def preflight(development,runtime=None):
    dev=Path(development).resolve()
    if not dev.is_dir():raise ValueError(f'Development folder not found: {dev}')
    plan=read(dev/'plan.json')
    # Chi doc tap development; khong dung final test de quyet dinh sua mo hinh.
    if plan.get('stage')!='development':
        raise ValueError('This script only accepts the saved development stage, never final test')
    # Dung dung runtime da luu voi thi nghiem, ke ca khi ma live da thay doi.
    runtime=Path(runtime).resolve() if runtime else dev/'source_snapshot/step7h/frozen_runtime'
    for name in ('channels.py','dep.py','continuous_data.py','metrics.py','config.py'):
        if not (runtime/'ris_noma'/name).is_file():raise ValueError(f'Missing frozen runtime file: {name}')
    for name in ('physics','dataset','stage_plan'):
        if not (dev/f'inputs/{name}.json').is_file():raise ValueError(f'Missing input: {name}.json')
    # Loai receipt khoi danh sach job: receipt la bang kiem tra, khong chua nghiem.
    files=sorted(p for p in (dev/'audit').glob('*.json') if not p.name.endswith('.receipt.json'))
    if not files:raise ValueError('No completed independent audit records found')
    total=0;layout_ids=set();ks=set()
    for path in files:
        obj=read(path);meta=obj.get('metadata',{})
        if meta.get('bank_role')!='development_audit' or not meta.get('bank_entropy'):
            raise ValueError(f'Wrong or missing bank role: {path.name}')
        if not all(r.get('returned') for r in obj['rows']):raise ValueError('Handle missing proposals before this audit')
        # Receipt goc co ten <job>.json.receipt.json; bam phai khop file audit.
        receipt=path.with_name(path.name+'.receipt.json')
        if not receipt.is_file() or read(receipt).get('sha256')!=digest(path):
            raise ValueError(f'Audit receipt does not match: {path.name}')
        layout_ids.add(obj['job']['layout_id']);ks.add(obj['job']['n_public']);total+=len(obj['rows'])
    paths=[dev/'plan.json',dev/'allocations_frozen.json',*(dev/f'inputs/{n}.json' for n in ('physics','dataset','stage_plan'))]
    paths+=sorted((runtime/'ris_noma').glob('*.py'))
    # Cache chi hop le khi dung cung cau hinh, dau vao va ma nguon dong bang.
    code_signature=hashlib.sha256(''.join(p.name+digest(p) for p in paths).encode()).hexdigest()
    info={'stage':'development','completed_bank_groups':len(files),'layouts':len(layout_ids),
          'public_counts':sorted(ks),'saved_proposal_rows':total,
          'audit_samples_per_group':plan['settings']['audit_samples'],
          'numpy':np.__version__,'scipy':scipy.__version__,'python':platform.python_version(),
          'code_and_input_signature':code_signature,'runtime_path':str(runtime)}
    return dev,runtime,files,info


def original_modules(runtime):
    # Uu tien package trong snapshot thay vi package trung ten o noi khac.
    sys.path.insert(0,str(runtime))
    names=['ris_noma.channels','ris_noma.continuous_data','ris_noma.dep','ris_noma.metrics']
    result=[importlib.import_module(n) for n in names]
    for m in result:
        # Kiem tra duong dan that de khong vo tinh nap ma dang phat trien.
        if not Path(m.__file__).resolve().is_relative_to(runtime):raise ValueError('Wrong ris_noma package was imported')
    return result


def process_group(path,dev,modules,signature,output):
    channels,continuous,dep,metrics=modules
    obj=read(path);job=obj['job'];metadata=obj['metadata'];jobid=job['id']
    cache=output/'cache_jobs'/f'{jobid}.json'
    # Giu ca phien ban NumPy/SciPy trong khoa cache de tranh tron ket qua.
    identity={'schema':SCHEMA,'audit_sha256':digest(path),'source_signature':signature,
              'numpy':np.__version__,'scipy':scipy.__version__}
    if cache.exists():
        saved=read(cache)
        if saved.get('identity')!=identity:
            raise ValueError(f'Cache differs from this data/runtime: {jobid}. Use another output folder.')
        return saved,True
    samples=int(metadata['bank_samples'])
    spec=read(dev/'inputs/stage_plan.json')['geometry_spec']
    # Tai tao hinh hoc tu cau hinh goc va kiem tra lai toa do da luu.
    c,layout,reconstructed=continuous.geometry_from(spec,read(dev/'inputs/physics.json'),read(dev/'inputs/dataset.json'),job,samples)
    if not np.allclose(layout.receiver_xy,metadata['receiver_xy'],rtol=0,atol=1e-12):
        raise ValueError(f'Reconstructed geometry mismatch: {jobid}')
    entropy=metadata['bank_entropy']
    started=time.perf_counter()
    # Entropy goc giup sinh lai dung bank audit; khong tao bank search moi.
    bank=channels.build_bank(c,layout,np.random.default_rng(np.random.SeedSequence(entropy)))
    # X va Y lay tu cung mau fading; cot cuoi la Willie. Chua nhan rho^2.
    x=np.abs(bank.h_tilde[:,-1])**2
    y=np.abs(bank.g_scalar_tilde[:,-1])**2
    # Var va cov phai dung chung mau so M-ddof de cong thuc tong nhat quan.
    ddof=int(c.get('moment_ddof',1))
    mx,my=float(x.mean()),float(y.mean());vx,vy=float(x.var(ddof=ddof)),float(y.var(ddof=ddof))
    covariance=float(np.cov(x,y,ddof=ddof)[0,1]);corr=covariance/math.sqrt(vx*vy)
    if not -1-1e-12<=corr<=1+1e-12:raise ArithmeticError('Invalid paired covariance')
    k2=c['kappa']**2;loss_rw=float(layout.loss_ru[-1]);noise_r=float(metrics.dbm_to_w(c['noise_dbm']['ris']))
    br=noise_r/loss_rw  # He so cong suat nhieu RIS sau suy hao RIS-Willie.
    shared={'job_id':jobid,'layout_id':job['layout_id'],'n_public':job['n_public'],'n_fading':samples,
            'sample_ddof':ddof,'bank_entropy':entropy,'X_mean':mx,'Y_mean':my,'X_var':vx,'Y_var':vy,
            'XY_covariance':covariance,'XY_correlation':corr,'original_bank_role':metadata['bank_role']}
    output_rows=[];memo={};gamma_error=0.;variance_error=0.;emp_error=0.;emp_checks=0
    for index,row in enumerate(obj['rows']):
        # Allocation luu theo [m_b, cac m_public, s]; xi la yeu cau DEP cua ca.
        allocation=row['allocation'];mb=float(allocation[0]);s=float(allocation[-1]);xi=float(row['xi'])
        # Cung phan bo va cong suat chi can tinh Gamma mot lan trong bank nay.
        key=(float(row['power_dbm']),tuple(allocation))
        if key not in memo:
            # Ham goc chuyen s thanh P_Alice va rho^2, giu nguyen mo hinh vat ly.
            cfg=dict(c,total_dbm=row['power_dbm']);budget=metrics.power_budget(cfg,layout.loss_ar,s)
            pa,rho2=budget['pa_w'],budget['rho2'];a1=(1+k2)*pa/(layout.loss_ar*loss_rw)
            means=[];base_vars=[];full_vars=[];cross=[];old_laws=[];full_laws=[]
            # H0 khong co stream Bob; H1 co Bob. Public power khong duoc chia lai.
            for ai in ((1-mb)*a1,a1):
                mean=rho2*(ai*mx+br*my)  # E[Z_i], khong doi khi them covariance.
                base=rho2**2*(ai*ai*vx+br*br*vy)  # Phuong sai cu, bo hang cheo.
                omitted=rho2**2*2*ai*br*covariance  # Hang 2*rho^4*a_i*b_r*Cov(X,Y).
                full=base+omitted  # Phuong sai day du cua tong hai bien phu thuoc.
                # Khong kep phuong sai loi ve epsilon de che sai so tinh toan.
                if full<=0:raise ArithmeticError('Nonpositive full variance; do not hide it with an epsilon')
                means.append(mean);base_vars.append(base);full_vars.append(full);cross.append(omitted)
                # Cung quy tac khop Gamma: k=mu^2/v, theta=v/mu; chi v thay doi.
                old_laws.append(dep.fit_gamma(mean,base));full_laws.append(dep.fit_gamma(mean,full))
            # Dung bo tim nguong goc cho ca hai cach, gom moi nghiem va gia tri bien.
            old=dep.minimize_gamma_dep(*old_laws);new=dep.minimize_gamma_dep(*full_laws)
            memo[key]={'gamma_old_recomputed':old['dep_min'],'gamma_with_covariance':new['dep_min'],
                       'gamma_change':new['dep_min']-old['dep_min'],
                       'h0_variance_base':base_vars[0],'h1_variance_base':base_vars[1],
                       'h0_variance_full':full_vars[0],'h1_variance_full':full_vars[1],
                       'h0_omitted_fraction_of_full':cross[0]/full_vars[0],
                       'h1_omitted_fraction_of_full':cross[1]/full_vars[1],
                       'noise_to_signal_coefficient_ratio_h1':br/a1,
                       'threshold_old_shift_w':old['shift_star_w'],'threshold_new_shift_w':new['shift_star_w']}
            # Moi bank tinh lai empirical cho dung mot nghiem tham chieu da dinh truoc.
            if index==0:
                z0=rho2*((1-mb)*a1*x+br*y);z1=rho2*(a1*x+br*y)
                # Var cua tong mau phai khop cong thuc co covariance tren cung cap X,Y.
                direct=(float(z0.var(ddof=ddof)),float(z1.var(ddof=ddof)))
                variance_error=max(abs(d-v)/v for d,v in zip(direct,full_vars))
                empirical=dep.minimize_empirical_dep(z0,z1)['dep']
                emp_error=abs(empirical-row['dep_empirical']);emp_checks=1
                if emp_error>EMPIRICAL_REPRO_TOL:
                    raise ValueError(f'Empirical DEP did not reproduce the saved bank: {jobid}, error={emp_error}')
        # Moi luot nghiem deu doi chieu Gamma cu voi ban luu, khong chi nghiem dau.
        values=memo[key];error=abs(values['gamma_old_recomputed']-row['dep_gamma']);gamma_error=max(gamma_error,error)
        if error>GAMMA_REPRO_TOL:raise ValueError(f'Baseline Gamma did not reproduce: {jobid}, error={error}')
        # Giu nguyen cac kiem tra QoS/outage va can thong ke da luu.
        non_dep=all(row['point_checks_without_dep'].values()) and all(row['bound_checks_without_dep'].values())
        old_pass=bool(non_dep and row['dep_gamma']>=xi and row['dep_lower']>=xi)
        if old_pass!=row['passed']:raise ValueError('Saved acceptance definition differs')
        # Ket luan gia dinh moi chi thay Gamma; khong sua nghiem hay empirical lower bound.
        new_pass=bool(non_dep and values['gamma_with_covariance']>=xi and row['dep_lower']>=xi)
        # Sai lech o day so voi empirical mau, khong phai DEP tong the da biet.
        e_old=values['gamma_old_recomputed']-row['dep_empirical'];e_new=values['gamma_with_covariance']-row['dep_empirical']
        output_rows.append({'job_id':jobid,'case_id':row['case_id'],'layout_id':job['layout_id'],
                            'n_public':job['n_public'],'method':row['method'],'budget':row['budget'],'replicate':row['replicate'],
                            'power_dbm':row['power_dbm'],'xi':xi,'mb':mb,'s':s,
                            'gamma_old_saved':row['dep_gamma'],**values,'dep_empirical_saved':row['dep_empirical'],
                            'dep_lower_saved':row['dep_lower'],'dep_dkw_subtraction':row['constants']['dep_subtraction'],
                            'signed_error_old':e_old,'signed_error_with_covariance':e_new,
                            'absolute_error_old':abs(e_old),'absolute_error_with_covariance':abs(e_new),
                            'absolute_error_change':abs(e_new)-abs(e_old),
                            'gamma_only_pass_old':row['dep_gamma']>=xi,'gamma_only_pass_with_covariance':values['gamma_with_covariance']>=xi,
                            'old_full_pass':old_pass,'counterfactual_full_pass_with_covariance':new_pass,
                            'bob_rate_saved':row['bob_rate']})
    result={'identity':identity,'moments':shared,'rows':output_rows,
            'checks':{'gamma_reproduction_max_abs_error':gamma_error,'empirical_reference_checks':emp_checks,
                      'empirical_reproduction_abs_error':emp_error,'variance_identity_max_relative_error':variance_error},
            'unique_allocations':len(memo),'seconds':time.perf_counter()-started}
    write_json(cache,result)
    # Xu ly tung bank va giai phong mang lon truoc khi sang bank tiep theo.
    del bank,x,y;gc.collect()
    return result,False


def numeric_summary(rows):
    # Tong hop theo luot nghiem; cac luot cung bo tri khong phai mau doc lap.
    old=np.array([r['signed_error_old'] for r in rows]);new=np.array([r['signed_error_with_covariance'] for r in rows])
    change=np.array([r['gamma_change'] for r in rows])
    return {'rows':len(rows),'mae_old':float(np.abs(old).mean()),'mae_with_covariance':float(np.abs(new).mean()),
            'rmse_old':float(np.sqrt(np.square(old).mean())),'rmse_with_covariance':float(np.sqrt(np.square(new).mean())),
            'max_absolute_error_old':float(np.abs(old).max()),'max_absolute_error_with_covariance':float(np.abs(new).max()),
            'gamma_change_min':float(change.min()),'gamma_change_max':float(change.max()),'gamma_change_abs_max':float(np.abs(change).max()),
            'closer_to_empirical_rows':int(np.sum(np.abs(new)<np.abs(old)-1e-14)),
            'farther_from_empirical_rows':int(np.sum(np.abs(new)>np.abs(old)+1e-14)),
            'gamma_only_decision_changes':sum(r['gamma_only_pass_old']!=r['gamma_only_pass_with_covariance'] for r in rows),
            'old_full_passes':sum(r['old_full_pass'] for r in rows),
            'counterfactual_full_passes':sum(r['counterfactual_full_pass_with_covariance'] for r in rows),
            'full_decision_changes':sum(r['old_full_pass']!=r['counterfactual_full_pass_with_covariance'] for r in rows)}


def aggregate(results,info,output,input_files,elapsed,mode):
    rows=[r for obj in results for r in obj['rows']];moments=[obj['moments'] for obj in results]
    write_csv(output/'comparison_rows.csv',rows);write_csv(output/'bank_moments.csv',moments)
    grouped=defaultdict(list)
    # Tach phuong phap va ngan sach B, khong gop short PSO 150/300/450 thanh mot.
    for r in rows:grouped[(r['method'],r['budget'])].append(r)
    table=[{'method':m,'budget':b,**numeric_summary(rr)} for (m,b),rr in sorted(grouped.items())]
    write_csv(output/'by_method_budget.csv',table)
    # Xuat them mot dong moi tinh huong de thay duoc cau truc nhieu luot/case.
    cases=defaultdict(list)
    for r in rows:cases[r['case_id']].append(r)
    case_table=[{'case_id':case,'layout_id':rr[0]['layout_id'],'n_public':rr[0]['n_public'],**numeric_summary(rr)} for case,rr in sorted(cases.items())]
    write_csv(output/'by_case.csv',case_table)
    corr=np.array([m['XY_correlation'] for m in moments])
    fractions=np.array([r[k] for r in rows for k in ('h0_omitted_fraction_of_full','h1_omitted_fraction_of_full')])
    # Vi du minh hoa la luot co thay doi Gamma lon nhat, khong phai nghiem toi uu moi.
    chosen=max(rows,key=lambda r:abs(r['gamma_change']))
    summary={'schema':SCHEMA,'mode':mode,'preflight':info,'groups_processed':len(results),
             'layouts_processed':len({m['layout_id'] for m in moments}),'cases_processed':len(cases),
             'total_regenerated_audit_realizations':sum(m['n_fading'] for m in moments),
             'overall':numeric_summary(rows),'by_method_budget':table,
             'correlation_min_median_max':np.quantile(corr,[0,.5,1]).tolist(),
             'omitted_variance_fraction_min_median_max':np.quantile(fractions,[0,.5,1]).tolist(),
             'max_old_gamma_reproduction_abs_error':max(o['checks']['gamma_reproduction_max_abs_error'] for o in results),
             'empirical_reference_checks':sum(o['checks']['empirical_reference_checks'] for o in results),
             'max_empirical_reference_reproduction_abs_error':max(o['checks']['empirical_reproduction_abs_error'] for o in results),
             'max_variance_identity_relative_error':max(o['checks']['variance_identity_max_relative_error'] for o in results),
             'example_largest_gamma_change':chosen,'original_files_verified_unchanged':len(input_files),
             'new_pso_runs':0,'new_training_runs':0,'final_test_used':False,'seconds':elapsed,
             'interpretation':'Fixed-proposal development diagnostic. The empirical values/bounds, allocations, rates, QoS and outage are unchanged. Counterfactual flags swap only the Gamma variance convention, without reoptimization. Pointwise error comparisons are not a proof of population-CDF accuracy.'}
    write_json(output/'summary.json',summary)
    print(json.dumps({'completed':True,'mode':mode,'groups':len(results),'cases':len(cases),**summary['overall'],
                      'output':str(output)},ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development',type=Path,default=Path('results/step7h_development32'))
    parser.add_argument('--runtime',type=Path)
    parser.add_argument('--output',type=Path,default=Path('results/covariance_audit'))
    # Moi lan goi chi chon mot che do: kiem tra, chay nhanh hoac chay day du.
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true');mode.add_argument('--quick',action='store_true');mode.add_argument('--full',action='store_true')
    args=parser.parse_args();dev,runtime,files,info=preflight(args.development,args.runtime)
    if args.check:
        print(json.dumps({'ready':True,**info},ensure_ascii=False,indent=2));return
    output=args.output.resolve()
    # Thu muc dau ra phai tach khoi bo thi nghiem goc va runtime dong bang.
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (dev,runtime)):
        raise ValueError('Output must be separate from the saved experiment and frozen runtime')
    output.mkdir(parents=True,exist_ok=True)
    if args.quick:
        # Lay bank dau tien cua moi K de thu nhanh ma van co du K=2,3,4,5.
        selected={}
        for path in files:selected.setdefault(read(path)['job']['n_public'],path)
        files=list(selected.values())
    before=inventory(dev);modules=original_modules(runtime);started=time.perf_counter();results=[]
    for i,path in enumerate(files,1):
        result,cached=process_group(path,dev,modules,info['code_and_input_signature'],output)
        results.append(result)
        print(f"[{i}/{len(files)}] {path.stem}: {'cached' if cached else 'computed'}, {len(result['rows'])} rows",flush=True)
    # Chi chap nhan ket qua khi toan bo file dau vao van giu nguyen noi dung.
    if before!=inventory(dev):raise RuntimeError('Original development data changed; do not accept this run')
    aggregate(results,info,output,before,time.perf_counter()-started,'quick' if args.quick else 'full')


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,RuntimeError,ArithmeticError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);raise SystemExit(2)
