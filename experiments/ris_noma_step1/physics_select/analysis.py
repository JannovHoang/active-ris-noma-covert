"""Predeclared global selection; independent audit never enters the ranking."""
from pathlib import Path
import numpy as np
from .design import groups
from .io import identity, immutable, load
from .proposals import require_proposals


def failed_checks(row):
    flags = {**row["point_checks_without_dep"], **row["bound_checks_without_dep"],
             **row["rf_checks"], **row["domain_checks"],
             "gamma_dep_ge_target": row["dep_gamma"] >= row["original_dep_target"],
             "empirical_dep_lower_ge_target": row["dep_lower"] >= row["original_dep_target"]}
    return [key for key, ok in flags.items() if not ok]


def aggregate(rows):
    if not rows:
        raise ValueError("Empty assessment population")
    passed = [r for r in rows if r["passed"]]
    failures = {}
    for r in rows:
        for name in failed_checks(r):
            failures[name] = failures.get(name, 0) + 1
    return {"rows": len(rows), "unique_scenarios": len({r["scenario_id"] for r in rows}),
            "passed": len(passed), "pass_rate": len(passed) / len(rows),
            "mean_gated_bob_rate": float(np.mean([r["gated_bob_rate"] for r in rows])),
            "mean_rate_passed": float(np.mean([r["bob_rate"] for r in passed])) if passed else None,
            "mean_bob_rate_all": float(np.mean([r["bob_rate"] for r in rows])),
            "failed_check_counts": failures}


def model_key(row):
    return (-row["passed"], -row["mean_gated_bob_rate"], row["validation_weighted_loss"],
            row["epoch"], row["seed"], row["delta"], row["variant_id"])


def selection_result(manifest, output):
    signature = manifest["manifest_sha256"]
    pool = require_proposals(output, signature)
    rows = {key: [] for key in pool["variants"]}
    hashes = {}
    for job in groups(manifest):
        value = load(Path(output) / "selection" / (job["id"] + ".json"), signature)
        if value["proposals_sha256"] != pool["proposals_sha256"]:
            raise ValueError("Model selection uses another proposal freeze")
        hashes[job["id"]] = identity(value)
        for case in value["cases"]:
            for a in case["rows"]:
                rows[a["variant_id"]].append(a)
    ranking = []
    for key, values in rows.items():
        ref = pool["variants"][key]
        if len(values) != manifest["counts"]["validation_scenarios"]:
            raise ValueError("A candidate was not evaluated on every planned validation case")
        ranking.append({"variant_id": key, "kind": ref["kind"], "seed": ref["seed"], "epoch": ref["epoch"],
                        "delta": ref["delta"], "validation_weighted_loss": ref["validation_errors"]["weighted_loss"],
                        **aggregate(values)})
    ranking.sort(key=lambda r: (r["kind"], model_key(r)))
    winners = {kind: min((r for r in ranking if r["kind"] == kind), key=model_key)["variant_id"]
               for kind in manifest["plan"]["architectures"]}
    return {"manifest_sha256": signature, "proposals_sha256": pool["proposals_sha256"],
            "selection_group_hashes": hashes, "ranking": ranking, "choices": winners,
            "choices_sha256": identity(winners), "audit_used_for_selection": False}


def freeze_models(manifest, output):
    value = selection_result(manifest, output)
    immutable(Path(output) / "model_selection.json", value, manifest["manifest_sha256"])
    return value


def require_models(manifest, output):
    signature = manifest["manifest_sha256"]
    value = load(Path(output) / "model_selection.json", signature)
    if (value["choices_sha256"] != identity(value["choices"]) or value["audit_used_for_selection"]
            or value["proposals_sha256"] != require_proposals(output, signature)["proposals_sha256"]):
        raise ValueError("Model choice was not frozen correctly")
    return value


def budget_decision(plan, rows):
    baseline = aggregate([r for r in rows if r["method"] == "full_pso"])
    reference_valid = baseline["passed"] > 0 and baseline["mean_gated_bob_rate"] > 0
    table = []
    for budget in plan["short_budgets"]:
        accepted = reference_valid
        row = {"budget": budget, "methods": {}}
        for method in ("random_short_pso", "gnn_short_pso", "mlp_short_pso"):
            m = aggregate([r for r in rows if r["method"] == method and r["budget"] == budget])
            ratio = m["mean_gated_bob_rate"] / baseline["mean_gated_bob_rate"] if reference_valid else None
            meets = bool(reference_valid and m["passed"] >= baseline["passed"] and ratio >= plan["retention_target"])
            row["methods"][method] = {**m, "gated_rate_retention": ratio, "meets_target": meets}
            if method != "random_short_pso":
                accepted = accepted and meets
        row["both_hybrids_meet_target"] = bool(accepted)
        table.append(row)
    eligible = [r["budget"] for r in table if r["both_hybrids_meet_target"]]
    return {"full_pso_reference": baseline, "reference_informative": reference_valid, "budget_table": table,
            "chosen_short_budget": min(eligible) if eligible else max(plan["short_budgets"]),
            "retention_target_met": bool(eligible), "fallback_largest_budget": not bool(eligible)}


def budget_result(manifest, output):
    signature = manifest["manifest_sha256"]
    models = require_models(manifest, output)
    search = load(Path(output) / "search_freeze.json", signature)
    rows, hashes = [], {}
    for job in groups(manifest, calibration=True):
        value = load(Path(output) / "budget" / (job["id"] + ".json"), signature)
        if value["search_freeze_sha256"] != search["search_freeze_sha256"]:
            raise ValueError("Budget assessment uses a different PSO proposal family")
        rows.extend(r for case in value["cases"] for r in case["rows"])
        hashes[job["id"]] = identity(value)
    pool = require_proposals(output, signature)
    chosen = {kind: pool["variants"][vid] for kind, vid in models["choices"].items()}
    value = {"manifest_sha256": signature, "schema": "physics_selection_protocol_v1",
             "training_manifest_sha256": manifest["training_manifest_sha256"], "dataset_sha256": manifest["dataset_sha256"],
             "profile": manifest["profile"], "normalizer_sha256": identity(manifest["normalizer"]),
             "model_selection_sha256": identity(models), "selected_models": chosen,
             "search_freeze_sha256": search["search_freeze_sha256"], "budget_group_hashes": hashes,
             "budget_selection": budget_decision(manifest["plan"], rows),
             "selection_rule": manifest["plan"]["ranking"], "budget_rule": manifest["plan"]["budget_rule"],
             "audit_used_for_selection": False, "final_test_used": False}
    value["protocol_sha256"] = identity(value)
    return value


def freeze_protocol(manifest, output):
    value = budget_result(manifest, output)
    immutable(Path(output) / "protocol.json", value, manifest["manifest_sha256"])
    return value


def require_protocol(manifest, output):
    value = load(Path(output) / "protocol.json", manifest["manifest_sha256"])
    if value["protocol_sha256"] != identity({k: v for k, v in value.items() if k != "protocol_sha256"}):
        raise ValueError("Selected protocol changed after freeze")
    if value["audit_used_for_selection"] or value["model_selection_sha256"] != identity(require_models(manifest, output)):
        raise ValueError("Independent confirmation cannot change model selection")
    return value


def summarize(manifest, output):
    signature = manifest["manifest_sha256"]
    protocol = require_protocol(manifest, output)
    direct, calibration, per_k = {}, [], []
    all_rows = []
    pso_runs = calls = 0
    paired = True
    for job in groups(manifest):
        saved = load(Path(output) / "audit" / (job["id"] + ".json"), signature)
        if saved["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Audit belongs to a different locked protocol")
        all_rows.extend({**r, "n_public": job["n_public"], "layout_id": job["layout_id"]} for r in saved["rows"])
    for kind in ("gnn", "mlp"):
        rows = [r for r in all_rows if r["method"] == kind + "_direct"]
        direct[kind] = {"model": protocol["selected_models"][kind], **aggregate(rows)}
        for k in sorted({r["n_public"] for r in rows}):
            per_k.append({"method": kind + "_direct", "n_public": k, **aggregate([r for r in rows if r["n_public"] == k])})
    for method in ("full_pso", "random_short_pso", "gnn_direct", "mlp_direct", "gnn_short_pso", "mlp_short_pso"):
        rows = [r for r in all_rows if r["method"] == method and r["layout_id"] in manifest["plan"]["calibration_layouts"]]
        calibration.append({"method": method, **aggregate(rows)})
    for job in groups(manifest, calibration=True):
        search = load(Path(output) / "search" / (job["id"] + ".json"), signature)
        for case in search["cases"]:
            for seed in manifest["plan"]["pso_seeds"]:
                values = [r for r in case["rows"] if r["pso_seed"] == seed]
                paired = paired and len({r["paired_random_swarm_sha256"] for r in values}) == 1
                paired = paired and len({identity(r["motion_entropy"]) for r in values}) == 1
            pso_runs += len(case["rows"])
            calls += sum(r["objective_evaluations"] for r in case["rows"])
    if (pso_runs != manifest["counts"]["planned_pso_runs"] or calls != manifest["counts"]["planned_objective_evaluations"]
            or len(all_rows) != manifest["counts"]["audit_assessments"] or not paired):
        raise ValueError("PSO pairing, assessment count or objective budget differs from plan")
    return {"schema": "physics_select_v1", "manifest_sha256": signature, "completed": True, "mode": manifest["plan"]["mode"],
            "protocol_sha256": protocol["protocol_sha256"], "counts": manifest["counts"],
            "selected_models": protocol["selected_models"], "chosen_short_budget": protocol["budget_selection"]["chosen_short_budget"],
            "budget_retention_target_met": protocol["budget_selection"]["retention_target_met"],
            "audit_direct_all_validation": direct, "audit_direct_by_k": per_k, "audit_calibration_six_methods": calibration,
            "new_pso_runs": pso_runs, "objective_evaluations": calls, "same_base_random_swarm_and_motion_keys": paired,
            "production_fading_banks": manifest["counts"]["planned_production_fading_banks"],
            "new_training_runs": 0, "optimizer_steps": 0, "new_label_rows": 0, "final_test_used": False,
            "reserved_test_generated": False, "audit_used_for_selection": False, "configuration_frozen": True,
            "scope": manifest["plan"]["scope"]}
