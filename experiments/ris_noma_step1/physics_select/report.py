"""Small public research tables; personal installation guidance stays separate."""
from pathlib import Path
from .analysis import require_models
from .io import table


def export_tables(manifest, summary, output):
    root = Path(output)
    model = require_models(manifest, output)
    fields = ["variant_id", "kind", "seed", "epoch", "delta", "validation_weighted_loss", "rows", "passed",
              "pass_rate", "mean_gated_bob_rate", "mean_rate_passed", "mean_bob_rate_all"]
    table(root / "model_ranking.csv", [{k: r[k] for k in fields} for r in model["ranking"]], fields)
    metrics = ["method", "rows", "unique_scenarios", "passed", "pass_rate", "mean_gated_bob_rate", "mean_rate_passed", "mean_bob_rate_all"]
    table(root / "audit_calibration.csv", [{k: r[k] for k in metrics} for r in summary["audit_calibration_six_methods"]], metrics)
    by_k = ["method", "n_public"] + metrics[1:]
    table(root / "audit_direct_by_k.csv", [{k: r[k] for k in by_k} for r in summary["audit_direct_by_k"]], by_k)
    lines = ["# Development selection results", "", "The model/delta and common short budget were frozen before independent audit.",
             "This is validation development evidence, not the final new-layout benchmark.", "", "| Architecture | Seed | Epoch | Delta | Audit passes | Cases |", "|---|---:|---:|---:|---:|---:|"]
    for kind, r in summary["audit_direct_all_validation"].items():
        m = r["model"]
        lines.append(f"| {kind.upper()} | {m['seed']} | {m['epoch']} | {m['delta']} | {r['passed']} | {r['rows']} |")
    lines += ["", f"Chosen short PSO budget: {summary['chosen_short_budget']}.",
              f"Both-hybrid retention target met on budget-selection bank: {summary['budget_retention_target_met']}.",
              "", "Pass-only rate, unconditional sample rate and zero-on-failure gated rate are reported separately in JSON/CSV.",
              "Direct calibration rows cover one prediction per case; PSO calibration rows cover every declared PSO seed.",
              "No audit outcome was used to revise the choice. No neural optimizer update or final-test access occurred."]
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
