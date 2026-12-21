"""Export per-case tables, plotting data and LaTeX fragments for both report languages."""
import csv
import json
import math
from dataclasses import dataclass

from .data import METHODS, KS, XIS, POWERS, PSO, FLAGS, check
from .figures import NAMES, fmt

DASH = '—'
FAILS = {
    'vi':dict(zip(FLAGS,('tổng tỷ phần','miền m_b','miền s','công suất Alice','công suất RIS',
                          'khuếch đại','SIC','QoS công khai','outage của Bob','DEP'))),
    'en':dict(zip(FLAGS,('power shares','m_b range','s range','Alice power','RIS power',
                          'amplification','SIC','public QoS','Bob outage','DEP')))}


@dataclass
class Table:
    name: str
    title: str
    heads: list
    rows: list
    note: str
    group: int = 0
    left: tuple = (0,)


def refs(d):
    # Use PSO seed 101 for each detailed reference allocation. A direct prediction has no PSO seed.
    return {m:d.trials[2,35,.85,m,'101' if m in PSO else ''] for m in METHODS}


def status(r,lang,reason=True):
    if r['passed']=='True':
        return 'Pass' if lang=='en' else 'Đạt'
    label = 'Fail' if lang=='en' else 'Trượt'
    if reason:
        label+=' ('+', '.join(FAILS[lang][f] for f in r['failed'].split('|'))+')'
    return label


def tables(d,lang):
    en=lang=='en'
    def txt(v,e):
        return e if en else v
    def num(v,n=5):
        return DASH if v in ('',None) else fmt(float(v),en,n)
    def dev(v):
        if v in ('',None):
            return DASH
        out=format(float(v),'.4g')
        return out if en else out.replace('.',',')
    def ratio(r):
        return str(r['passed'])+'/'+str(r['attempts'])
    method=txt('Phương pháp','Method')
    passed=txt('Đạt/tổng','Passed/total')
    state=txt('Kết quả','Status')
    names=NAMES[lang]
    note=txt('Tốc độ tính bằng bit/s/Hz. Chỉ lấy các lượt đạt trong cùng một hàng. SD là độ lệch chuẩn mẫu của tốc độ Bob, cần ít nhất hai lượt đạt. Mỗi lượt có một DEP thực nghiệm nhỏ nhất. Bảng ghi trung bình các giá trị này. Dấu gạch dài chỉ số liệu không xác định.',
             'Rates are in bit/s/Hz. Each row uses its own feasible runs. SD is the sample standard deviation of Bob’s rate and requires at least two passes. DEP is the mean of the per-run empirical minima. A dash indicates an undefined statistic.')
    # Separate the trained count K=2 from the extrapolation case K=6 at the same five DEP targets.
    for k,letter in [(2,'a'),(6,'b')]:
        rows=[]
        for x in XIS:
            for m in METHODS:
                r=d.points[k,35,x,m]
                rows.append([num(x,2),names[m],ratio(r),num(r['bob_rate'],6),dev(r['bob_rate_std']),
                             num(r['dep_min'],6),num(r['mb']),num(r['s'])])
        label=txt('Ngoại suy','Extrapolation') if k==6 else txt('K đã gặp khi học','K seen in training')
        yield Table('B1'+letter,txt('Bảng 1','Table 1')+f'({letter}) · K = {k}, 35 dBm · '+label,
                    ['ξ_req',method,passed,'R_b','SD','DEP','m_b','s'],rows,note,6,(1,))
    # Show actual allocations for the reference condition. An average allocation across
    # seeds could violate the constraints even if all contributing solutions passed.
    fixed=refs(d)
    order=json.loads(fixed['full']['order_user_ids'])
    sic=' → '.join(['C'+str(j) for j in order]+['Bob'])
    tags=[txt('Đạt','Pass'),txt('Trượt','Fail')]
    a,b=[],[]
    for m,r in fixed.items():
        a.append([names[m],r['seed'] or DASH]+[num(r[t],6) for t in ('mb','m_1','m_2','s','bob_rate_raw')]
                 +[status(r,lang,False)])
        b.append([names[m]]+[num(r[t],6) for t in ('dep_empirical','r_c1','r_c2','bob_outage')]
                 +[tags[int(r['ok_sic']=='False')]]+[num(r[t]) for t in ('pa_nominal_w','pr_nominal_w','rho2')]
                 +[status(r,lang,False)])
    failed=[names[m]+' · '+status(r,lang) for m,r in fixed.items() if r['passed']=='False']
    extra=' / '.join(failed) if failed else txt('Cả sáu lượt đều đạt.','All six trials passed.')
    yield Table('B2a',txt('Bảng 2(a) · Phân bổ tại K = 2, 35 dBm và DEP yêu cầu 0,85',
                          'Table 2(a) · Allocations at K = 2, 35 dBm and required DEP 0.85'),
                [method,'Seed','m_b','m_1','m_2','s','R_b',state],a,
                txt('Dùng seed 101 với PSO và một dự đoán đã hiệu chỉnh với mỗi mạng trực tiếp. Các tỷ phần tại Alice cộng thành 1 trước khi làm tròn. Tốc độ thô của lượt trượt chỉ để phân tích. Thứ tự SIC tại Bob là ',
                    'PSO uses seed 101. Each direct prediction includes calibration. Alice’s shares sum to one before rounding. A failed trial’s raw rate is for diagnosis only. Bob’s SIC order is ')+sic+'.')
    yield Table('B2b',txt('Bảng 2(b) · Kiểm định sáu nghiệm của Bảng 2(a)',
                          'Table 2(b) · Constraint checks for the six allocations in Table 2(a)'),
                [method,'DEP','R_C1','R_C2','Outage','SIC','P_a (W)','P_r (W)','ρ²',state],b,
                txt('DEP thực nghiệm nhỏ nhất phải đạt 0,85. Từng người dùng công khai cần đạt 0,20 bit/s/Hz. Outage toàn chuỗi của Bob tối đa 0,10. Giới hạn của Alice, Active RIS và hệ số khuếch đại công suất lần lượt là 10 W, 1 W và 1.000. ',
                    'The empirical minimum DEP must reach 0.85. Each public rate must reach 0.20 bit/s/Hz. The maximum full-chain outage at Bob is 0.10. The limits on Alice, the Active RIS and element power amplification are 10 W, 1 W and 1,000. ')+extra)
    for kflag in (False,True):
        vals=KS if kflag else POWERS
        rows=[]
        for v in vals:
            k,p=(v,35) if kflag else (2,v)
            rows.append([str(v)]+[ratio(d.points[k,p,.85,m]) for m in METHODS])
        title=txt('Lượt đạt ở Hình ','Pass counts for Figure ')+('3' if kflag else '2')
        yield Table('N_F3' if kflag else 'N_F2',title,['K' if kflag else 'dBm']+list(names.values()),rows,
                    txt('Một lần suy luận cho mỗi mạng trực tiếp và ba seed cho mỗi phương pháp có PSO.',
                        'Each direct method has one inference and each PSO method has three seeds.'))
    rows=[]
    for k in (2,6):
        for m in PSO:
            items=[r for r in d.convergence if r['k']==k and r['method']==m]
            spans=[]
            for r in items:
                n=r['feasible_seeds']
                # Compress consecutive sweeps only when the number of feasible seeds stays
                # constant. The CSV still lists the individual seed IDs for every sweep.
                if not spans or n!=spans[-1][-1]:
                    spans.append([r['sweep'],r['sweep'],n])
                else:
                    spans[-1][1]=r['sweep']
            for start,end,n in spans:
                rows.append([str(k),names[m],str(start) if start==end else f'{start}–{end}',str(n)+'/3'])
    yield Table('N_F5',txt('Số seed đóng góp ở Hình 5','Contributing seeds in Figure 5'),
                ['K',method,txt('Vòng','Sweeps'),txt('Seed đạt/tổng','Feasible seeds/total')],rows,
                txt('Gộp các vòng liên tiếp có cùng số seed đạt điều kiện tìm kiếm. Danh sách seed riêng từng vòng nằm trong F5.csv.',
                    'Consecutive sweeps with the same count share a row. F5.csv lists the contributing seeds at each sweep.'),0,(1,))
    det=d.info['detector']
    rows=[]
    for key,label in [('gamma','Gamma'),('empirical',txt('Thực nghiệm','Empirical'))]:
        mask=d.curve['optimum_'+key]
        rows.append([label,num(10*math.log10(1000*det['threshold_'+key+'_w']),6)]+
                    [num(d.curve[f+'_'+key][mask][0],6) for f in ('pfa','pmd','dep')])
    r=fixed['full']
    vector=',  '.join(t+' = '+num(r[t],6) for t in ('mb','m_1','m_2','s')).replace('mb =','m_b =')
    yield Table('Willie_min',txt('Ngưỡng tối ưu của Willie','Optimal thresholds at Willie'),
                [txt('Cách tính','Model'),'λ* (dBm)','P_FA','P_MD','DEP'],rows,
                txt('Bố trí ','Layout ')+str(d.info['controlled_layout'])+' · '+names['full']+' · K = 2 · 35 dBm · ξ_req = '+
                num(.85,2)+' · seed 101 · '+status(r,lang)+'. '+vector+'. '+
                txt('Dùng cùng 100.000 cặp mẫu kiểm thử và ước lượng ngưỡng riêng cho mỗi đường.',
                    'Both curves use the same 100,000 test pairs and their own minimizing thresholds.'))
    rows,flags=[],[]
    # The sampled tables use counts and timing by K.
    # Report separate violations for each constraint.
    for k in KS:
        for m in METHODS:
            r=d.by_k[k,m]
            rows.append([str(k),names[m],ratio(r),str(r['failed']),num(r['pass_percent'],2),
                         str(r['search_missing']) if m in PSO else DASH,num(r['mean_allocation_ms'],3)])
            flags.append([str(k),names[m]]+[str(r['violations_'+f]) for f in FLAGS])
    yield Table('B3a',txt('Bảng 3(a) · Tỷ lệ đạt và thời gian tạo phân bổ','Table 3(a) · Pass rates and allocation times'),
                ['K',method,passed,txt('Trượt','Failed'),txt('Đạt (%)','Pass (%)'),txt('PSO chưa đạt','PSO misses'),'ms/'+txt('lượt','run')],rows,
                txt('Cột PSO chưa đạt đếm số lượt kết thúc tìm kiếm mà chưa có nghiệm thỏa điều kiện tìm kiếm. Cột trượt đếm theo kiểm định cuối. Thời gian tính trên tất cả các lượt, kể cả lượt trượt.',
                    'PSO misses count runs without a feasible candidate at search termination. Failures use the final assessment. Timing includes all attempts.'),6,(1,))
    yield Table('B3b',txt('Bảng 3(b) · Số lượt vi phạm từng điều kiện','Table 3(b) · Violations by constraint'),
                ['K',method,txt('Tổng m','Sum m'),'m_b','s','Alice','RIS','ρ²','SIC','QoS','Outage','DEP'],flags,
                txt('Mỗi lượt có thể vi phạm nhiều điều kiện. Cột tổng m kiểm tra tổng các tỷ phần tại Alice. Đếm lượt trượt một lần theo Bảng 3(a).',
                    'A trial may violate multiple constraints. Sum m checks the shares at Alice. Table 3(a) counts each failed trial once.'),6,(1,))


def write_csv(path,rows):
    rows=list(rows)
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=tuple(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export_data(d,folder):
    folder.mkdir()
    for k,letter in ((2,'a'),(6,'b')):
        write_csv(folder/f'B1{letter}.csv',(d.points[k,35,x,m] for x in XIS for m in METHODS))
    write_csv(folder/'B2.csv',refs(d).values())
    write_csv(folder/'F2.csv',(d.points[2,p,.85,m] for p in POWERS for m in METHODS))
    write_csv(folder/'F3.csv',(d.points[k,35,.85,m] for k in KS for m in METHODS))
    write_csv(folder/'F5.csv',d.convergence)
    write_csv(folder/'B3.csv',(d.by_k[k,m] for k in KS for m in METHODS))
    write_csv(folder/'Willie.csv',(dict(zip(d.curve,values)) for values in zip(*d.curve.values(),strict=True)))
    # Export receiver coordinates so a reader can reconstruct each controlled geometry.
    coords=[]
    for record in d.layout['by_k']:
        k=record['k']
        names=['Alice','Active RIS','Bob']+[f'C{i}' for i in range(1,k+1)]+['Willie']
        xy=[d.cfg['alice_m'],d.cfg['ris_m'],*record['receiver_xy']]
        for node,(x,y) in zip(names,xy,strict=True):
            coords.append(dict(layout=d.info['controlled_layout'],k=k,node=node,x_m=x,y_m=y))
    write_csv(folder/'coordinates.csv',coords)


def tex(s):
    symbols={'ξ_req':r'$\xi_{\rm req}$','ρ²':r'$\rho^2$','λ* (dBm)':r'$\lambda^*$ (dBm)',
             'm_b':'$m_b$','m_1':'$m_1$','m_2':'$m_2$','s':'$s$','R_b':'$R_b$',
             'R_C1':'$R_{C_1}$','R_C2':'$R_{C_2}$','P_a (W)':'$P_a$ (W)','P_r (W)':'$P_r$ (W)',
             'P_FA':r'$P_{\rm FA}$','P_MD':r'$P_{\rm MD}$',DASH:'---'}
    return symbols.get(s,s.replace('%',r'\%').replace('–','--').replace('’',"'").replace('_',r'\_'))


# Escape data for LaTeX and check every row against its column headings.
def write_tex(t,folder):
    cols=''.join('l' if i in t.left else 'r' for i in range(len(t.heads)))
    lines=['% '+t.title,'% '+t.note,'% graphicx',r'\begingroup%',r'\setlength{\tabcolsep}{4pt}%',
           r'\renewcommand{\arraystretch}{1.13}%',r'\resizebox{\ifdim\width>\linewidth .999\linewidth\else\width\fi}{!}{%',
           r'\begin{tabular}{@{}'+cols+'@{}}',r'\hline']
    for i,row in enumerate([t.heads,*t.rows]):
        check(len(t.heads)==len(row),'Unexpected table width')
        if i==1 or (t.group and i>1 and (i-1)%t.group==0):
            lines.append(r'\hline')
        lines.append(' & '.join(map(tex,row))+r' \\')
    lines.extend([r'\hline',r'\end{tabular}%','}%',r'\endgroup%',''])
    (folder/(t.name+'.tex')).write_text('\n'.join(lines),encoding='utf-8')
