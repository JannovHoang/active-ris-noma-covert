"""Plot the best feasible solution at each sweep of a single full PSO run."""
from pathlib import Path
from tempfile import TemporaryDirectory

from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded, signed, verified
from physics_update.runtime import digest
from physics_update.v2.scenario import PROFILE
from .inputs import ROOT

FIG = ROOT/'figures'/'ris_noma_12'/'selection'
FILES = ('H4_full_pso.png','H4_full_pso.pdf')


def draw(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    import numpy as np

    require([r['sweep'] for r in rows] == list(range(1,61)), 'Incomplete H4 history')
    first = rows[0]
    x = np.arange(1,61)
    series = (('bob_rate_bit_s_hz','(a) Tốc độ của Bob','bit/s/Hz','#17669C'),
              ('mb',r'(b) Tỷ phần công suất của Bob, $m_b$','Tỷ phần','#804B9D'),
              ('s',r'(c) Tỷ phần công suất dành cho RIS, $s$','Tỷ phần','#087968'),
              ('dep_gamma_min','(d) DEP Gamma tối thiểu tại Willie','Tổng xác suất lỗi','#185583'))
    theme = {'font.family':'DejaVu Serif', 'font.size':10, 'pdf.fonttype':42,
             'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.8,
             'axes.edgecolor':'#63778B','text.color':'#152D44','axes.labelcolor':'#152D44',
             'xtick.color':'#2D4357','ytick.color':'#2D4357'}
    def number(v):
        return f'{v:.4f}'.replace('.',',')
    with plt.rc_context(theme):
        fig, axes = plt.subplots(2,2,figsize=(10,6.3))
        fig.subplots_adjust(left=.093, right=.978, top=.934, bottom=.182, wspace=.27, hspace=.56)
        for ax, (field, title, label, color) in zip(axes.flat,series):
            # Leave gaps until a feasible particle appears. A
            # missing solution has no reported rate.
            y = np.array([r[field] if r['gbest_feasible'] else np.nan for r in rows])
            ax.set_title(title, fontsize=11, weight='bold', pad=8)
            ax.set_xlim(.3,60.7)
            ax.set_xticks([1,10,20,30,40,50,60])
            ax.set_xlabel('Vòng PSO')
            ax.set_ylabel(label, labelpad=6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda n, pos:f'{n:g}'.replace('.',',')))
            ax.set_axisbelow(True)
            ax.grid(color='#D7E1E8', linewidth=.55)
            if np.isfinite(y).any():
                ax.step(x,y,where='post',color=color,lw=1.85)
                visible = np.flatnonzero(np.isfinite(y))
                edge = [visible[0],visible[-1]]
                ax.plot(x[edge],y[edge],ls='none',marker='o',ms=4.2,color=color,clip_on=False)
            else:
                ax.text(.5,.6,'Chưa có nghiệm hợp lệ',ha='center',transform=ax.transAxes)
            # Draw the required DEP and the stricter Gamma
            # search target as separate reference lines.
            if field == 'dep_gamma_min':
                ax.axhline(first['xi'],color='#A33936',lw=1.55,ls='--',
                           label='DEP yêu cầu  '+number(first['xi']))
                ax.axhline(first['search_target'],color='#BD6409',lw=1.7,ls=':',
                           label='DEP dùng khi tìm kiếm  '+number(first['search_target']))
                ax.margins(y=.09)
        fig.legend(*axes[1,1].get_legend_handles_labels(),loc='lower center',ncol=2,
                   bbox_to_anchor=(.525,.017),frameon=False,handlelength=2.8,columnspacing=2.4)
        for name in FILES:
            fig.savefig(path/name, dpi=320, facecolor='white')
        plt.close(fig)


def export_figure(info, sample, read_only):
    require(FIG.resolve() == FIG, 'Unexpected H4 output path')
    if not FIG.exists():
        if read_only:
            raise FileNotFoundError(FIG)
        FIG.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.writing_',dir=FIG.parent) as tmp:
            path = Path(tmp)/'ready'
            path.mkdir()
            draw(sample, path)
            index = signed(dict(profile=PROFILE, report_sha256=info['sha256'],
                          files={f:digest(path/f) for f in FILES}))
            (path/'index.json').write_text(encoded(index),encoding='utf-8',newline='\n')
            path.rename(FIG)
    # Only reuse a figure if its source report and both image files match the recorded digests.
    index = verified(FIG/'index.json')
    require(index['report_sha256'] == info['sha256'] and
            index['files'] == {f:digest(FIG/f) for f in FILES}, 'Figure or selection changed')
    print(FIG/FILES[0])
