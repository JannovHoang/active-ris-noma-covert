"""S08.1. Ve tu cac moc da ghi nhan, khong ngoai suy sau khi dung."""
from math import nan

import matplotlib
# Backend khong can cua so do hoa, dung duoc tren may chay tu dong.
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .convergence import CASES, METHODS, _same
from .pso_baseline import SWARM

INK, MUTED = "#152a3f", "#425a70"
STYLES = {
    "AO": dict(label="AO-SCA-Brent", color="#00776a", marker="D", ms=5.8, lw=1.9),
    "PSO5": dict(label="PSO 5 vòng", color="#ba4d00", marker="s", ms=7.4,
                 markerfacecolor="white", markeredgewidth=1.4, lw=1.8, ls="--"),
    "PSO60": dict(label="PSO 60 vòng", color="#164f90", marker="o", ms=4.4, lw=1.45),
}


def _xy(points, axis):
    # De dut net khi chua co seed kha thi. Khong gan toc do bang 0.
    return ([p[axis] for p in points],
            [nan if p["rb_search"] is None else p["rb_search"] for p in points])


def _axes(ax, ticks, cost):
    xlabel = "Số lần đánh giá đầy đủ trong một lần chạy" if cost else "Số vòng lặp"
    ax.grid(axis="y", color="#d9e3eb", lw=.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ("bottom", "left"):
        ax.spines[edge].set_color("#91a7b8")
    ax.set_xticks(ticks)
    ax.tick_params(labelsize=10, colors=MUTED, length=3, pad=4)
    ax.margins(x=.035, y=.20 if cost else .13)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    # Giu cung so chu so thap phan tren moi truc, ke ca khi phong to doan cuoi.
    gap = ax.get_yticks()[1] - ax.get_yticks()[0]
    digits = max(1, len(f"{gap:.7f}".rstrip("0").split(".")[1]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.{digits}f}".replace(".", ",")))
    ax.set_xlabel(xlabel, fontsize=10.5, color=INK, labelpad=6)
    ax.set_ylabel(r"$R_b$ (bit/s/Hz)", fontsize=10.5, color=INK, labelpad=6)


def _figure(curves, axis):
    cost = axis == "evaluations"
    title = ("Hội tụ theo số lần đánh giá phương án" if cost else "Hội tụ theo số vòng lặp")
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))
    fig.subplots_adjust(left=.088, right=.965, top=.785, bottom=.166, wspace=.26, hspace=.64)
    fig.text(.042, .942, title, color=INK, weight="bold", fontsize=19)
    fig.text(.043, .899, "Bố trí 60000    •    35 dBm    •    DEP yêu cầu 0,85    •    "
             "10.000 mẫu tìm kiếm    •    Ngưỡng DEP Gamma 0,86", color=MUTED, fontsize=11)
    limit = 5 * SWARM if cost else 5
    left_ticks = [i * SWARM if cost else i for i in range(6)]
    right_ticks = [150, 300, 600, 900, 1200, 1500, 1800] if cost else [1, 10, 20, 30, 40, 50, 60]

    for (left, right), c in zip(axes, CASES, strict=True):
        # Tach hai tinh huong truoc khi loc theo phuong phap. Moi hang co thang doc rieng.
        rows = [r for r in curves if _same(r, c)]
        early = "150 lần đánh giá đầu" if cost else "5 vòng đầu"
        left.set_title(f"K = {c['k']}    ·    {early}", loc="left", pad=10, color=INK,
                       weight="bold", fontsize=12)
        right.set_title(f"K = {c['k']}    ·    PSO 60 vòng" +
                        (" từ lần đánh giá thứ 150" if cost else " từ vòng 1 đến 60"),
                        loc="left", pad=10, color=INK, weight="bold", fontsize=12)
        for m in METHODS:
            points = [p for p in rows if p["method"] == m]
            # Khi so sanh chi phi, chi cap nhat duong khi co them moc quan sat.
            small = [p for p in points if p[axis] <= limit]
            left.plot(*_xy(small, axis), drawstyle="steps-post" if cost else "default",
                      **STYLES[m])
            if m == "AO" and cost:
                # Ghi dung chi phi tich luy cua cac moc AO, ke ca diem dau.
                for p in small:
                    left.annotate(str(p[axis]), (p[axis], p["rb_search"]), xytext=(0, 8),
                                  textcoords="offset points", ha="center", fontsize=9.5,
                                  bbox=dict(facecolor="white", edgecolor="none", pad=.2),
                                  color=STYLES[m]["color"], weight="bold")
            if m == "PSO60":
                tail = [p for p in points if not cost or p[axis] >= limit]
                right.step(*_xy(tail, axis), where="post", lw=1.65, color=STYLES[m]["color"],
                           marker="o", ms=3.2, markevery=[0, len(tail)-1])
        # Chi ghi mot nhan chung neu hai lich PSO co cung tap seed kha thi.
        short = [p for p in rows if p["method"] == "PSO5"]
        full = [p for p in rows if p["method"] == "PSO60"]
        if any(p["feasible_runs"] < p["runs"] for p in short):
            for i, p in enumerate(short):
                if (p["rb_search"] is None or p["contributing_seeds"] != full[i]["contributing_seeds"]
                        or (i and p["feasible_runs"] == short[i-1]["feasible_runs"])):
                    continue
                left.annotate(f'{p["feasible_runs"]}/{p["runs"]}', (p[axis], p["rb_search"]),
                              xytext=(0, 10), textcoords="offset points", ha="center",
                              color=MUTED, fontsize=9.5)
        _axes(left, left_ticks, cost)
        _axes(right, right_ticks, cost)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .851),
               fontsize=11.5, labelcolor=INK, frameon=False, ncol=3, columnspacing=3.2)
    note = ("AO tính cả khởi tạo. PSO đánh giá 30 hạt mỗi vòng. Số lần đánh giá không biểu thị thời gian chạy."
            if cost else "Vòng 0 là nghiệm khởi tạo của AO. PSO 5 vòng và PSO 60 vòng có lịch giảm trọng số quán tính riêng.")
    fig.text(.043, .067, note, fontsize=10.1, color=INK)
    fig.text(.043, .035, r"PSO lấy trung bình $R_b$ trên các seed đã có nghiệm khả thi trong cùng tình huống. "
             "Phân số cho biết số seed đóng góp.",
             fontsize=10.1, color=MUTED)
    return fig


def draw(folder, curves):
    # PDF vector dung cho LaTeX, PNG dung de xem nhanh tren Windows.
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans", "savefig.facecolor": "white"}):
        with PdfPages(folder / "convergence.pdf", metadata={"Title": "S08.1 | AO-SCA-Brent và PSO"}) as pdf:
            for axis in ("round", "evaluations"):
                fig = _figure(curves, axis)
                try:
                    pdf.savefig(fig)
                    fig.savefig(folder / f"convergence_{axis}.pdf")
                    fig.savefig(folder / f"convergence_{axis}.png", dpi=240)
                finally:
                    plt.close(fig)
