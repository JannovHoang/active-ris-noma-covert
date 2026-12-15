"""Concise research outputs, complete case CSVs and publication-ready plots."""
import json
from pathlib import Path
import numpy as np
from physics_select.analysis import failed_checks
from .analysis import audit_rows
from .io import table


def flat_methods(populations):
    rows = []
    for pop in populations:
        for r in pop["methods"]:
            rows.append({k: r[k] for k in ("population", "method", "layout_clusters", "rows", "unique_scenarios", "passed",
                "pass_rate", "mean_gated_bob_rate", "mean_rate_passed", "mean_bob_rate_all", "mean_instrumented_allocation_seconds",
                "median_instrumented_allocation_seconds", "p95_instrumented_allocation_seconds")})
    return rows


def export_tables(manifest, summary, output):
    root = Path(output)
    for name, pops in (("by_regime", summary["by_regime"]), ("by_k", summary["by_k"])):
        rows = flat_methods(pops)
        table(root / (name + ".csv"), rows, list(rows[0]))
    contrasts = [r for pop in summary["by_regime"] + summary["by_k"] for r in pop["paired_contrasts"]]
    table(root / "paired_comparisons.csv", contrasts, list(contrasts[0]))
    raw = []
    for r in audit_rows(manifest, output):
        raw.append({k: r[k] for k in ("scenario_id", "layout_id", "n_public", "regime", "method", "pso_seed", "budget",
                    "passed", "passed_rf", "passed_communication", "bob_rate", "gated_bob_rate", "allocation_seconds",
                    "dep_gamma", "dep_empirical", "dep_lower", "original_dep_target", "bob_outage", "bob_outage_upper",
                    "p0_w", "pa_nominal_w", "pr_nominal_w", "alice_mean_rf_w", "ris_mean_rf_w", "rho2")} |
                   {"mb": r["allocation_original_id"][0], "s": r["allocation_original_id"][-1],
                    "allocation_original_id": json.dumps(r["allocation_original_id"]), "failed_checks": ";".join(failed_checks(r))})
    table(root / "assessments.csv", raw, list(raw[0]))
    failures = [{"population": pop["name"], "method": r["method"], "check": name, "failed_rows": number}
                for pop in summary["by_regime"] for r in pop["methods"] for name, number in r["failed_check_counts"].items()]
    table(root / "failure_counts.csv", failures, ["population", "method", "check", "failed_rows"])
    lines = ["# Updated-physics six-method benchmark", "", "Model, delta and budget choices were fixed on development data.",
             "No final audit result was used to change allocations or select the protocol.", ""]
    for pop in summary["by_regime"]:
        lines += ["## " + pop["name"], "", "| Method | Passed / rows | Unique scenarios | Gated rate | Rate on passed cases |",
                  "|---|---:|---:|---:|---:|"]
        for r in pop["methods"]:
            conditional = "undefined" if r["mean_rate_passed"] is None else f"{r['mean_rate_passed']:.6f}"
            lines.append(f"| {r['method']} | {r['passed']}/{r['rows']} | {r['unique_scenarios']} | {r['mean_gated_bob_rate']:.6f} | {conditional} |")
        lines += [""]
    lines += ["Rates are in bit/s/Hz. Direct methods have one output per scenario; PSO methods retain all three declared seeds.",
              "Pointwise percentile intervals and paired differences resample complete layout clusters, preserving K/case/seed dependence.",
              "Mean RF limits are simulator assumptions, not measured peak/DC hardware certificates.",
              "Instrumented allocation times exclude bank generation, model loading, independent audit and disk I/O; parallel-run values are not deployment latency.",
              "Diagnostic check mode does not access reserved final layouts.", ""]
    # Ghi LF ro rang tren Windows de Git khong bao CR la trailing whitespace.
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    plot_summary(manifest, summary, root)


def plot_summary(manifest, summary, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = manifest["plan"]["methods"]
    labels = ["Full PSO", "Random-PSO", "GNN", "MLP", "GNN-PSO", "MLP-PSO"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(methods))
    for index, pop in enumerate(summary["by_regime"]):
        lookup = {r["method"]: r for r in pop["methods"]}
        for ax, key in zip(axes, ("pass_rate", "mean_gated_bob_rate")):
            point = np.asarray([lookup[m][key] for m in methods])
            ci = np.asarray([lookup[m]["bootstrap_95_percentile"][key] for m in methods])
            error = np.maximum(0, np.vstack((point - ci[:, 0], ci[:, 1] - point)))
            ax.bar(x + (index - .5) * .36, point, .36, yerr=error, capsize=2,
                   label="Seen K" if pop["name"] == "seen_k" else "Unseen K=6")
            ax.set_xticks(x, labels, rotation=30, ha="right"); ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    axes[0].set_ylabel("Physical pass fraction"); axes[0].set_ylim(0, 1.08)
    axes[1].set_ylabel("Zero-on-failure Bob rate (bit/s/Hz)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "benchmark.png", dpi=170)
    fig.savefig(root / "benchmark.pdf")
    plt.close(fig)
