"""Plot the mean training and validation losses with one standard deviation across seeds."""
from pathlib import Path
from tempfile import TemporaryDirectory

from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded, signed, verified
from physics_update.v2.scenario import PROFILE
from physics_train.io import digest
from .dataset import FIG, KINDS, LAST

NAMES = ('H3_training_loss.png', 'H3_training_loss.pdf')


def draw(curve, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.patches import Patch
    import numpy as np

    # Show the full history and a second view of the small changes after epoch 20.
    colors = (('train', 'Trung bình huấn luyện', '#145B99', '-'),
              ('validation', 'Trung bình xác thực', '#BF500C', '--'))
    x = np.arange(LAST + 1)
    series = {}
    for kind in KINDS:
        rows = [r for r in curve if r['kind'] == kind]
        require([r['epoch'] for r in rows] == x.tolist(), 'Missing training epochs')
        for key, *rest in colors:
            y = np.array([r[key+'_mean'] for r in rows])
            sd = np.array([r[key+'_sd'] for r in rows])
            series[kind, key] = (y, y-sd, y+sd)
    # Share the vertical limits across architectures so visual differences remain comparable.
    low = min(v[1].min() for v in series.values())
    high = max(v[2].max() for v in series.values())
    zlo = min(v[1][20:].min() for v in series.values())
    zhi = max(v[2][20:].max() for v in series.values())
    pad = max((zhi-zlo)*.10, 1.e-12)
    theme = {'font.family':'DejaVu Serif', 'font.size':10, 'pdf.fonttype':42,
             'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.8,
             'axes.edgecolor':'#587084', 'text.color':'#142C40',
             'xtick.color':'#263F51', 'ytick.color':'#263F51', 'axes.labelcolor':'#142C40'}
    with plt.rc_context(theme):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.45), sharey=True)
        fig.subplots_adjust(left=.103, right=.982, bottom=.247, top=.895, wspace=.14)
        for i, (ax, kind) in enumerate(zip(axes, KINDS)):
            ax.set_title(('(a) GNN', '(b) MLP')[i], fontsize=12, weight='bold', pad=10)
            ax.set_xlim(-2, LAST+2)
            ax.set_xticks([0, 50, 100, 150, 200])
            ax.set_xlabel('Epoch', labelpad=4)
            if i == 0:
                label = 'Mất mát có trọng số' + (' (thang log)' if low > 0 else '')
                ax.set_ylabel(label, labelpad=6)
            # A logarithmic scale requires a positive lower edge for every uncertainty band.
            if low > 0:
                ax.set_yscale('log')
                ax.set_ylim(low*.89, high*1.22)
                ticks = [t for t in (.00075, .001, .002, .005, .01, .02) if low*.89 <= t <= high*1.22]
                if len(ticks) >= 3:
                    ax.set_yticks(ticks, [f'{t:g}'.replace('.', ',') for t in ticks])
                ax.yaxis.set_minor_locator(ticker.NullLocator())
            zoom = ax.inset_axes([.245, .385, .71, .47])
            zoom.set_xlim(20, LAST)
            zoom.set_ylim(zlo-pad, zhi+pad)
            zoom.set_xticks([20, 80, 140, 200])
            zoom.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
            zoom.yaxis.set_major_formatter(ticker.FuncFormatter(
                lambda a, pos: f'{a*1000:.3f}'.replace('.', ',')))
            zoom.set_title(r'Epoch 20–200  ($\times 10^{-3}$)', fontsize=9, pad=4)
            zoom.tick_params(labelsize=8, length=2.7)
            for a in (ax, zoom):
                a.set_axisbelow(True)
                a.grid(color='#D9E1E7', linewidth=.55)
            # The band shows variation across three training runs at the same epoch.
            for key, label, color, style in colors:
                y, lo, hi = series[kind, key]
                for a, lw in ((ax, 1.6), (zoom, 1.05)):
                    a.fill_between(x, lo, hi, color=color, alpha=.20, linewidth=0)
                    a.plot(x, y, color=color, ls=style, lw=lw, label=label)
        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Patch(color='#91A2B0', alpha=.45))
        labels.append('Dải ±1 độ lệch chuẩn qua 3 seed')
        fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, handlelength=2.7,
                   bbox_to_anchor=(.52,.014), columnspacing=1.6)
        for name in NAMES:
            fig.savefig(dest / name, dpi=320, facecolor='white')
        plt.close(fig)


def make_figure(report, curve, read_only):
    require(FIG.resolve() == FIG, 'Redirected figure path')
    if not FIG.exists():
        if read_only:
            raise FileNotFoundError(FIG)
        FIG.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.writing_', dir=FIG.parent) as tmp:
            dest = Path(tmp) / 'ready'
            dest.mkdir()
            draw(curve, dest)
            info = signed(dict(profile=PROFILE, report_sha256=report['sha256'],
                files={name:digest(dest / name) for name in NAMES}))
            (dest / 'index.json').write_text(encoded(info), encoding='utf-8', newline='\n')
            dest.rename(FIG)
    # Check that the images belong to the same T10 report before reusing them.
    info = verified(FIG / 'index.json')
    require(info['report_sha256'] == report['sha256'] and
            info['files'] == {name:digest(FIG / name) for name in NAMES}, 'Changed figure or report')
