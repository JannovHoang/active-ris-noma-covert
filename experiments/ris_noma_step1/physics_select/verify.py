"""Recompute choices and every stored acceptance decision without new PSO."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from physics_data.design import geometry
from physics_data.physics import verify_assessment
from physics_data.replay import close_values
from physics_update.allocations import decode
from physics_train.report import validate_saved_predictions
from .analysis import budget_result, require_models, require_protocol, selection_result, summarize
from .design import groups, role_alpha, role_family
from .engine import audit_allocations
from .io import checked, identity, load, save, verify_inventory
from .physics import CachedAssessment, context, entropy
from .proposals import calibrated, order_of, proposal_group, require_proposals


def verify_all(runtime, manifest, inputs, output, complete=True, notify=print):
    sig, root, plan = manifest["manifest_sha256"], Path(output), manifest["plan"]
    if complete:
        verify_inventory(root, sig)
    pool = require_proposals(root, sig)
    inferences = {}
    for key, ref in manifest["candidate_checkpoints"].items():
        saved = load(root / "inference" / (key + ".json"), sig)
        if saved["checkpoint_sha256"] != ref["sha256"]:
            raise ValueError("Inference/checkpoint identity mismatch")
        validate_saved_predictions({"rows": saved["rows"], "metrics": saved["regression_metrics"]}, inputs["rows"])
        inferences[key] = {r["scenario_id"]: r["allocation_original_id"] for r in saved["rows"]}
    for job in groups(manifest):
        pg = proposal_group(root, sig, job["id"])
        source_rows = inputs["by_group"][job["id"]]
        if [r["scenario_id"] for r in pg["cases"]] != [r["scenario_id"] for r in source_rows]:
            raise ValueError("Frozen proposal cases differ from the input split")
        for row, source in zip(pg["cases"], source_rows):
            if pg["order"] != order_of(source) or row["power_dbm"] != source["power_dbm"] or row["xi"] != source["xi"]:
                raise ValueError("Frozen SIC order or scenario parameters changed")
            for vid, v in pool["variants"].items():
                expected = calibrated(inferences[v["checkpoint_id"]][row["scenario_id"]], v["delta"], source["graph"]["physical_bounds"])
                if row["allocations"][vid] != expected:
                    raise ValueError("Calibration differs from frozen checkpoint predictions")
    if require_models(manifest, root) != selection_result(manifest, root):
        raise ValueError("Model choice differs from the predeclared ranking")
    if require_protocol(manifest, root) != budget_result(manifest, root):
        raise ValueError("Budget/protocol differs from the predeclared rule")
    total = 0
    for role in ("selection", "budget", "audit"):
        family, alpha = role_family(manifest, role), role_alpha(manifest, role)
        adapter = {"profile": manifest["profile"], "plan": {role + "_samples": plan[role + "_samples"]},
                   "counts": {role + "_family_size": family, "alpha_per_group_and_role": alpha}}
        role_jobs = groups(manifest, role == "budget")
        for i, job in enumerate(role_jobs, 1):
            c, layout, _ = geometry(runtime, job, plan[role + "_samples"])
            pg = proposal_group(root, sig, job["id"])
            source = {r["scenario_id"]: r for r in pg["cases"]}
            record = load(root / role / (job["id"] + ".json"), sig)
            expected_entropy = entropy(runtime, job, plan, role)
            if record["job"] != job or record["bank"]["entropy"] != expected_entropy or record["bank"]["samples"] != plan[role + "_samples"]:
                raise ValueError("Assessment bank identity differs from the role plan")
            if role == "selection":
                expected_rows = {(r["scenario_id"], vid): a for r in pg["cases"] for vid, a in r["allocations"].items()}
                actual = [r for case in record["cases"] for r in case["rows"]]
                keys = [(r["scenario_id"], r["variant_id"]) for r in actual]
            elif role == "budget":
                search = load(root / "search" / (job["id"] + ".json"), sig)
                expected_rows = {(case["scenario_id"], r["id"]): r["allocation_original_id"] for case in search["cases"] for r in case["rows"]}
                actual = [r for case in record["cases"] for r in case["rows"]]
                keys = [(r["scenario_id"], r["id"]) for r in actual]
            else:
                _, chosen = audit_allocations(manifest, root, job)
                expected_rows = {(r["scenario_id"], r.get("id", r.get("variant_id"))): r["allocation_original_id"] for r in chosen}
                actual = record["rows"]
                keys = [(r["scenario_id"], r.get("id", r.get("variant_id"))) for r in actual]
            if len(set(keys)) != len(keys) or set(keys) != set(expected_rows):
                raise ValueError("Assessment inventory differs from its planned candidate family")
            for key, value in zip(keys, actual):
                row = source[value["scenario_id"]]
                cc = deepcopy(c); cc["total_dbm"] = row["power_dbm"]
                verify_assessment(runtime, cc, layout, pg["order"], expected_rows[key], row["xi"], value, adapter, role)
                total += 1
            notify(f"Verify {role} {i}/{len(role_jobs)}: {job['id']}", flush=True)
    summary = summarize(manifest, root)
    if complete and load(root / "summary.json", sig) != summary:
        raise ValueError("Recomputed summary differs from the completed output")
    return {"manifest_sha256": sig, "completed": True, "assessment_rows_verified": total,
            "checkpoint_calibrations_verified": manifest["counts"]["model_assessments"],
            "model_and_budget_selection_recomputed": True, "original_statistical_checks_recomputed": True,
            "new_pso_runs": 0, "new_training_runs": 0, "optimizer_steps": 0,
            "new_fading_bank_generations": 0, "final_test_used": False}


def replay(runtime, manifest, output):
    sig = manifest["manifest_sha256"]
    protocol_before = require_protocol(manifest, output)
    n = 0
    chosen_jobs = [j for j in groups(manifest) if j["id"] in manifest["plan"]["replay_group_ids"]]
    if len(chosen_jobs) != 2:
        raise ValueError("Replay requires both predeclared audit groups")
    for job in chosen_jobs:
        pg, allocations = audit_allocations(manifest, output, job)
        rows = {r["scenario_id"]: r for r in pg["cases"]}
        c, layout, bank, _ = context(runtime, job, manifest["plan"], "audit")
        scorer = CachedAssessment(runtime, c, layout, bank, pg["order"], manifest["profile"])
        saved = load(Path(output) / "audit" / (job["id"] + ".json"), sig)
        for proposal, recorded in zip(allocations, saved["rows"]):
            actual = {**proposal, **scorer.assess(rows[proposal["scenario_id"]], proposal["allocation_original_id"],
                                                 role_family(manifest, "audit"), role_alpha(manifest, "audit"))}
            close_values(actual, recorded)
            n += 1
        del bank, scorer
    if protocol_before != require_protocol(manifest, output):
        raise ValueError("Audit replay changed the locked selection")
    return {"manifest_sha256": sig, "completed": True, "group_ids": [j["id"] for j in chosen_jobs],
            "audit_rows_recomputed": n, "replayed_fading_banks": 2, "new_pso_runs": 0, "new_training_runs": 0,
            "optimizer_steps": 0, "final_test_used": False,
            "scope": "Replay of predeclared saved audit streams; not a new independent acceptance test."}
