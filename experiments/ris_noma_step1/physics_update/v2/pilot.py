"""Thử kết nối trên ba bố trí riêng, không sử dụng dữ liệu chính thức."""
from datetime import datetime
import json
import numpy as np

from .scenario import P, PROFILE, cases, accepted_layouts, search_context, fading
from .radio import calibrated
from .evaluator import Evaluator
from .learning import graph_for, fit, predict
from .search import solve, choose_label, by_k


def trial_labels(rt, record, k, split):
    """Không dùng mẫu kiểm định để chọn lại nhãn, kể cả khi trượt kiểm định."""
    c, layout, bank, order = search_context(rt, record, k)
    case = cases(record["layout_id"])[0]
    search = Evaluator(rt, c, layout, bank, order, case)
    graph = graph_for(search, split)
    candidate = solve(search, P["label_seed"], 1800)

    def independent(role):
        new_bank = fading(rt, c, layout, role)
        fresh = Evaluator(rt, c, layout, new_bank, order, case)
        return fresh.assess(candidate["allocation"])

    selected = independent("selection")
    label, reason = choose_label(candidate, selected)
    audit = independent("audit") if label is not None else None
    if audit and (audit["allocation"] != label or audit["entropy"] == selected["entropy"]):
        raise AssertionError("Invalid independent label audit")
    return dict(graph=graph, label=label, missing_reason=reason, pso=candidate,
                selection=selected, audit=audit)


def pilot(rt):
    """Chạy nhỏ để phát hiện lỗi kết nối. Không chọn ngân sách hoặc delta tại đây."""
    log, data, nets, curves = [], {}, {}, []
    info = {"scope": "pilot_only", "profile": PROFILE, "screen": log,
            "training_seed": 7, "training_epochs": 3, "delta": 0., "short_budget": 150}
    for split, first in (("train", 931000), ("validation", 932000)):
        record, = accepted_layouts(rt, first, first+100, [2, 5], 1, log.append)
        print("Pilot", split, "layout", record["layout_id"], flush=True)
        data[split] = [trial_labels(rt, record, k, split) for k in (2, 5)]
    for kind in ("gnn", "mlp"):
        model, norm, history, _, epoch = fit(rt, kind, 7, data["train"], data["validation"], epochs=3)
        nets[kind] = model, norm
        info[kind + "_best_epoch"] = epoch
        curves.extend(history)
    # Tập đối chiếu nhỏ được tách khỏi các dải mã 30000, 40000 và 50000.
    example, = accepted_layouts(rt, 933000, 933100, [2, 3, 4, 5, 6], 1, log.append)
    c, layout, bank, order = search_context(rt, example, 6)
    case = cases(example["layout_id"])[0]
    obj = Evaluator(rt, c, layout, bank, order, case)
    graph = graph_for(obj, "test")
    direct = {}
    for kind, (model, norm) in nets.items():
        predicted = predict(rt, model, [graph], norm)[0]
        direct[kind] = calibrated(predicted, info["delta"], graph["physical_bounds"]).tolist()
    runs = []
    for seed in P["evaluation_seeds"]:
        print("Pilot K=6, seed", seed, flush=True)
        for name, budget, start in (("full", 1800, None), ("short", 150, None),
                                    ("gnn_pso", 150, direct["gnn"]), ("mlp_pso", 150, direct["mlp"])):
            runs.append(dict(solve(obj, seed, budget, start), method=name))
    # Chốt 14 phân bổ rồi mới sinh một bộ mẫu chấm chung.
    final = Evaluator(rt, c, layout, fading(rt, c, layout, "test"), order, case)
    rows = [dict(final.assess(y), method=name, seed=None) for name, y in direct.items()]
    rows += [dict(final.assess(r["allocation"]), method=r["method"], seed=r["seed"],
                  search_feasible=r["search_feasible"]) for r in runs]
    summary = by_k(rows)
    if len(rows) != 14 or len(summary) != 6 or sum(len(r["history"]) for r in runs) != 225:
        raise ArithmeticError("Unexpected pilot size")
    return dict(info, labels=data, history=curves, pso=runs, assessments=rows, by_k=summary)


def save_pilot(rt, record):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ..runtime import digest
    from .scenario import HERE
    name = datetime.now().strftime("pilot_%Y%m%d_%H%M%S_%f")

    def folder(category):
        dest = rt.repo / category / "ris_noma_v2" / "pilot" / name
        if not dest.resolve().is_relative_to(rt.repo / category / "ris_noma_v2" / "pilot"):
            raise ValueError("Unsafe pilot output location")
        dest.mkdir(parents=True, exist_ok=False)
        return dest

    results, figures = folder("results"), folder("figures")
    import platform
    import scipy
    import torch
    record["environment"] = dict(platform=platform.system(), python=platform.python_version(),
                                 numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__))
    record["configuration"] = P
    record["sources"] = {p.name: digest(p, text=True) for p in sorted(HERE.iterdir())
                         if p.suffix in (".json", ".py")}
    (results / "pilot.json").write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                                   allow_nan=False), encoding="utf-8")
    fig, plots = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    fig.suptitle("Chạy thử kỹ thuật  •  Không dùng làm kết quả chính thức", fontweight="bold")
    for kind, color in (("gnn", "#11689a"), ("mlp", "#bb531d")):
        history = [h for h in record["history"] if h["kind"] == kind]
        for series, label, style in (("train", "học", "-"), ("validation", "xác thực", "--")):
            plots[0].plot([r["epoch"] for r in history], [r[series+"_weighted_loss"] for r in history],
                          color=color, ls=style, marker="o", ms=4, label=f"{kind.upper()} • {label}")
    plots[0].set_yscale("log")
    plots[0].set(xlabel="Epoch", ylabel="Mất mát có trọng số (thang log)", title="Kiểm tra huấn luyện", xticks=range(4))
    runs = [s for s in record["pso"] if s["method"] == "full"]
    for run, color in zip(runs, ("#11689a", "#bb531d", "#007964")):
        history = run["history"]
        plots[1].plot([r["sweep"] for r in history],
                      [r["gbest_score"] if r["gbest_feasible"] else np.nan for r in history],
                      lw=1.8, label=f'Seed {run["seed"]}', color=color)
    plots[1].set(xlabel="Vòng PSO", ylabel="Tốc độ Bob (bit/s/Hz)", title="PSO đầy đủ • K = 6")
    for ax in plots:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    fig.savefig(figures / "pilot.png", dpi=160)
    plt.close(fig)
    return results, figures
