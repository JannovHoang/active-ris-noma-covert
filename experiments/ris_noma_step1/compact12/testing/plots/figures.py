"""Plot controlled cases at their specified coordinates, even when several curves overlap."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, LogLocator


from .data import KS, XIS, POWERS, METHODS, PSO

COLORS=dict(zip(METHODS,('#181D25','#D76709','#008963','#C94184','#1264BE','#8244B6')))
MARK=dict(zip(METHODS,('s','v','o','^','D','P')))
DASH=dict(zip(METHODS,('-',(0,(5,2)),(0,(5,1.7,1,1.7)),(0,(1.3,1.3)),(0,(7,2)),(0,(3,1,1,1)))))
NAMES={
 'vi':dict(zip(METHODS,('PSO đầy đủ','PSO ngắn ngẫu nhiên','GNN trực tiếp','Pooled MLP trực tiếp',
                         'GNN + PSO ngắn','Pooled MLP + PSO ngắn'))),
 'en':dict(zip(METHODS,('Full PSO','Random short PSO','Direct GNN','Direct pooled MLP',
                         'GNN + short PSO','Pooled MLP + short PSO')))}
STEMS=('F1_DEP','F2_power','F3_users','F4_allocation','F5_PSO','Willie','Pass_by_K','Time_by_K')
TITLES={
 'vi':('Ảnh hưởng của yêu cầu che giấu','Ảnh hưởng của tổng công suất','Số người dùng công khai',
       'Phân bổ công suất','Hội tụ của PSO','Ngưỡng phát hiện tại Willie','Tỷ lệ lượt đạt','Thời gian tạo phân bổ'),
 'en':('Covertness requirement','Total power','Public user count','Power allocation',
       'PSO convergence','Detection threshold at Willie','Feasibility rate','Allocation time')}
INK='#152C43'
GRAY='#475D71'


def fmt(v, en, digits=2):
    s=f'{v:.{digits}f}'
    if not en:
        s=s.replace('.',',')
    return s


def nice(v, en):
    s=f'{v:.6f}'.rstrip('0').rstrip('.')
    if s=='-0':
        s='0'
    return s if en else s.replace('.',',')


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans',
        'figure.facecolor':'white', 'font.size':10,'axes.titlesize':11.4,'axes.titleweight':'bold',
        'axes.titlepad':8, 'axes.labelsize':10.4, 'axes.edgecolor':'#8396A5',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
        'xtick.color':GRAY,'ytick.color':GRAY,'xtick.labelsize':9.5,'ytick.labelsize':9.5,
        'xtick.major.size':3,'ytick.major.size':3,'text.color':INK,'axes.labelcolor':INK,
        'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})


def save(fig,folder,stem):
    try:
        for ext in ('pdf','png'):
            fig.savefig(folder/(stem+'.'+ext),dpi=300,bbox_inches='tight',pad_inches=.09)
    finally:
        plt.close(fig)


def axis(ax,en):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#DCE5EB',lw=.75)
    ax.grid(axis='x',color='#EDF2F5',lw=.55)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:nice(v,en)))
    ax.margins(x=.055,y=.12)


def line_kw(m):
    size=(6.6,6.5,6.1,6.3,5.6,5.8)[METHODS.index(m)]
    return dict(color=COLORS[m],ls=DASH[m],marker=MARK[m],ms=size,lw=1.6,
        markerfacecolor='none' if m in ('full','short','gnn','mlp') else COLORS[m],
        markeredgewidth=1.15 if m not in ('gnn_pso','mlp_pso') else .6,
        markeredgecolor=COLORS[m] if m not in ('gnn_pso','mlp_pso') else 'white')


def legend(fig,lang,which=METHODS,y=.01,extra=None):
    handles=[Line2D([],[],**line_kw(m),label=NAMES[lang][m]) for m in which]
    if extra:
        handles.extend(extra)
    # Matplotlib fills legend columns first. Reorder the handles so the labels read across rows.
    cols=3 if len(which)==6 else 2
    if not extra:
        handles=[h for i in range(cols) for h in handles[i::cols]]
    fig.legend(handles=handles,ncol=cols,loc='lower center',bbox_to_anchor=(.5,y),
               fontsize=9.1,handlelength=2.65,handletextpad=.55,columnspacing=1.6,borderaxespad=.15)


def labels(k,en):
    return ('K = 2' if k==2 else ('K = 6   ·   Extrapolation' if en else 'K = 6   ·   Ngoại suy'))


def add_curves(ax,series,x):
    empty=False
    for m,ys in series.items():
        # Preserve missing feasible rates as gaps instead of plotting spurious zeros.
        vals=np.array([np.nan if v is None or v=='' else float(v) for v in ys])
        missing=~np.isfinite(vals)
        ax.plot(x,vals,**line_kw(m))
        if missing.any():
            empty=True
            # Put failure markers just above the axes. They do not represent measured rates.
            ax.plot(np.asarray(x)[missing],np.full(missing.sum(),1.012),transform=ax.get_xaxis_transform(),
                    marker='x',mew=1.4,ms=5.4,ls='none',color=COLORS[m],clip_on=False)
    return empty


def comparisons(d,folder,lang,idx):
    en=lang=='en'
    vs=idx in (1,4)
    x=XIS if vs else (POWERS if idx==2 else KS)
    xlab=(r'Required DEP $\xi_{\mathrm{req}}$' if en else r'DEP yêu cầu $\xi_{\mathrm{req}}$') if vs else (
        (r'Total power $P_{\mathrm{tot}}$ (dBm)' if en else r'Tổng công suất $P_{\mathrm{tot}}$ (dBm)')
        if idx==2 else ('Public user count K' if en else 'Số người dùng công khai K'))
    fields={1:('bob_rate','dep_min'),2:('bob_rate','dep_min'),3:('bob_rate','min_public_rate'),4:('mb','s')}[idx]
    axesnames={'bob_rate':r'$R_b$ (bit/s/Hz)','dep_min':'Empirical min. DEP' if en else 'DEP thực nghiệm nhỏ nhất',
       'min_public_rate':r'$\min_j R_{C_j}$ (bit/s/Hz)',
       'mb':r"Bob’s share $m_b$" if en else r'Tỷ phần của Bob $m_b$',
       's':r'Active RIS share $s$' if en else r'Tỷ phần của Active RIS $s$'}
    fig,axes=plt.subplots(2,2 if vs else 1,figsize=(9.25 if vs else 8.25,6.9 if vs else 6.55),
                         sharey='row',sharex=True,squeeze=False)
    fig.subplots_adjust(left=.104,right=.975,bottom=.225,top=.93 if vs else .97,wspace=.12,hspace=.22)
    empty=False
    for col,k in enumerate((2,6) if vs else (2,)):
        # Use the same (K, power, required DEP) tuples for all methods on the
        # controlled layout. Vary only the horizontal-axis parameter in a given sweep.
        path=([(k,35,v) for v in x] if vs else ([(2,v,.85) for v in x] if idx==2 else [(v,35,.85) for v in x]))
        if vs:
            axes[0,col].set_title(labels(k,en))
        for row,key in enumerate(fields):
            ax=axes[row,col]
            axis(ax,en)
            if not col:
                ax.set_ylabel(axesnames[key])
            if idx==3:
                ax.axvspan(5.56,6.25,color='#EDF3FB',zorder=0)
                ax.set_xlim(1.8,6.22)
            if key=='dep_min':
                ax.plot(x,x if vs else [.85]*len(x),color=GRAY,ls=(0,(3,2)),lw=1.4,zorder=1.6)
            if key=='min_public_rate':
                ax.axhline(.2,color=GRAY,ls=(0,(3,2)),lw=1.4,zorder=1.6)
            series={m:[d.points[(*point,m)][key] for point in path] for m in METHODS}
            empty=add_curves(ax,series,x) or empty
            ax.set_xticks(x,[fmt(v,en) if vs else str(v) for v in x])
            if row:
                ax.set_xlabel(xlab)
            if not any(y!='' for ys in series.values() for y in ys):
                ax.text(.5,.56,'No feasible run' if en else 'Không có lượt đạt',ha='center',
                        transform=ax.transAxes,color=GRAY,backgroundcolor='white')
    legend(fig,lang,y=.041)
    notes=[]
    if idx in (1,2):
        val='' if idx==1 else ' ('+fmt(.85,en)+')'
        notes.append(('Grey dashed line at the required DEP' if en else 'Nét đứt xám biểu thị DEP yêu cầu')+val)
    if idx==3:
        notes.append('Grey dashed line at public QoS (0.20)   ·   Shading for K = 6' if en else
                     'Nét đứt xám biểu thị QoS công khai (0,20)   ·   Vùng tô màu ứng với K = 6')
    if empty:
        notes.append('×  No feasible run' if en else '×  Không có lượt đạt')
    if notes:
        fig.text(.5,.012,'      '.join(notes),color=GRAY,fontsize=8.6,ha='center')
    save(fig,folder,STEMS[idx-1])


def convergence(d,folder,lang):
    en=lang=='en'
    fig,axes=plt.subplots(2,2,figsize=(9.25,6.6),sharey='row')
    fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.92,hspace=.38,wspace=.12)
    for c,k in enumerate((2,6)):
        for j in (0,1):
            ax=axes[j,c]
            axis(ax,en)
            if not c:
                ax.set_ylabel((r'Best feasible $R_b$' if en else r'$R_b$ tốt nhất đạt yêu cầu')+'\n(bit/s/Hz)')
            if not j:
                ax.set_title(labels(k,en))
            end=d.info['budgets']['short' if j else 'full']//30
            # The lower panels use the actual short PSO budget
            # so all four searches cover the same sweeps.
            x=list(range(1,end+1))
            for m in (PSO if j else ('full',)):
                rows=[r for r in d.convergence if r['k']==k and r['method']==m and r['sweep'] in x]
                # Skip sweeps for which none of the seeds has found a feasible solution yet.
                y=[r['best_search_rate'] if r['feasible_seeds'] else np.nan for r in rows]
                opts=line_kw(m)
                if not j:
                    opts.update(ms=3.5,markerfacecolor=COLORS[m],markeredgewidth=.2)
                ax.plot(x,y,**opts)
            ax.set_xticks(x if j else [1,10,20,30,40,50,60])
            ax.set_xlabel(((f'First {end} sweeps' if en else f'{end} vòng đầu') if j else
                          ('Full PSO sweep' if en else 'Vòng lặp PSO đầy đủ')))
            if not any(np.isfinite(l.get_ydata()).any() for l in ax.lines):
                ax.text(.5,.5,'No feasible seed' if en else 'Chưa có seed đạt',ha='center',transform=ax.transAxes)
    legend(fig,lang,PSO)
    save(fig,folder,STEMS[4])


def willie(d,folder,lang):
    en=lang=='en'
    t=d.curve
    meta=d.info['detector']
    fig,axes=plt.subplots(1,2,figsize=(9.25,3.95))
    fig.subplots_adjust(left=.081,right=.977,top=.90,bottom=.27,wspace=.32)
    x=t['lambda_dbm']
    t1=x[t['optimum_gamma']][0]
    t2=x[t['optimum_empirical']][0]
    delta=max(1.9,1.4*abs(t1-t2))
    lo,hi=min(t1,t2)-delta,max(t1,t2)+delta
    for col,ax in enumerate(axes):
        axis(ax,en)
        ax.set_title((('Detection errors','Near the minima') if en else ('Xác suất lỗi phát hiện','Lân cận hai cực tiểu'))[col])
        ax.set_xlabel(('Threshold' if en else 'Ngưỡng')+r' $\lambda$ (dBm)')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda i,_:nice(i,en)))
        sel=(x>=lo)&(x<=hi) if col else np.ones_like(x,dtype=bool)
        # Plot each detector's saved minimum on its own curve. Their optimal thresholds may differ.
        for key,c,ls,n,m in [('gamma','#105CAE','-','Gamma DEP' if en else 'DEP Gamma','o'),
                ('empirical','#CB5D03','--','Empirical DEP' if en else 'DEP thực nghiệm','s')]:
            y=t['dep_'+key]
            ax.plot(x[sel],y[sel],color=c,lw=1.8 if not col else 1.5,ls=ls,label=n)
            ax.plot(x[t['optimum_'+key]],meta['dep_'+key],marker=m,ms=6.6,ls='none',mec='white',mew=.85,color=c,zorder=5)
        if not col:
            ax.plot(x,t['pfa_gamma'],color='#00805D',lw=1.65,ls='-.',label=r'$P_{\mathrm{FA}}$ (Gamma)')
            ax.plot(x,t['pmd_gamma'],color='#7944AD',lw=1.85,ls=':',label=r'$P_{\mathrm{MD}}$ (Gamma)')
            ax.set_ylim(-.025,1.04)
            ax.set_ylabel('Probability / DEP' if en else 'Xác suất và tổng lỗi')
        else:
            ax.set_ylabel('DEP')
            ax.set_xlim(lo,hi)
            ax.margins(y=.15)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower center',ncol=4,fontsize=9,columnspacing=1.8)
    save(fig,folder,STEMS[5])


def comparison_by_k(d,folder,lang,timing):
    en=lang=='en'
    fig=plt.figure(figsize=(9.25,5.65))
    ax=fig.add_axes((.285,.495,.675,.46))
    axis(ax,en)
    ax.set_xticks(KS,[f'K = {k}' for k in KS])
    ax.set_xlim(1.5,6.5)
    ax.grid(visible=False,axis='x')
    ax.axvspan(5.5,6.5,color='#F0F5FB',zorder=0)
    # Use a log time axis to show fast network inference and full PSO in the same panel.
    if timing:
        ax.set_ylabel('Allocation time (ms)' if en else 'Thời gian phân bổ (ms)')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
        ax.grid(visible=True,axis='y',which='minor',lw=.4,alpha=.25)
    else:
        ax.set_ylim(0,100)
        ax.set_yticks(range(0,101,20))
        ax.set_ylabel('Pass rate (%)' if en else 'Tỷ lệ đạt (%)')
    table=fig.add_axes((.0,.016,.96,.407))
    table.set_xlim(-.61,6.5)
    table.set_ylim(0,7)
    table.axis('off')
    note=('Mean time per attempt (ms)' if en else 'Trung bình mỗi lượt (ms)') if timing else (
        'Passed / attempts' if en else 'Lượt đạt / tổng lượt')
    table.text(-.59,6.53,note,weight='bold',size=9.4,va='center',color=GRAY)
    for k in KS:
        table.text(k,6.53,f'K = {k}',size=9.2,weight='bold',va='center',ha='center',color=GRAY)
    # Show counts or mean times next to the plot, grouped by method and K.
    for i,m in enumerate(METHODS):
        entries=[d.by_k[k,m] for k in KS]
        color=COLORS[m]
        y=5.5-i
        xx=np.array(KS)+(i-2.5)*.133
        if timing:
            ax.plot(xx,[r['mean_allocation_ms'] for r in entries],linestyle='none',color=color,marker=MARK[m],ms=6)
        else:
            ax.bar(xx,[r['pass_percent'] for r in entries],.126,color=color,linewidth=0)
        if i%2==0:
            table.axhspan(y-.48,y+.48,color='#EFF4F7')
        table.plot(-.52,y,marker=MARK[m] if timing else 's',color=color,ms=6.4)
        table.text(-.39,y,NAMES[lang][m],va='center',fontsize=9.05)
        for k,r in zip(KS,entries):
            text=fmt(r['mean_allocation_ms'],en,2) if timing else f"{r['passed']}/{r['attempts']}"
            table.text(k,y,text,ha='center',va='center',fontsize=9.35)
    save(fig,folder,STEMS[7 if timing else 6])


def render(d,folder,lang):
    style()
    for idx in range(1,5):
        comparisons(d,folder,lang,idx)
    convergence(d,folder,lang)
    willie(d,folder,lang)
    for timing in (False,True):
        comparison_by_k(d,folder,lang,timing)
