"""Recompute descriptive tables and verify the frozen candidate/audit protocol."""
import csv
from collections import defaultdict
import numpy as np
from physics_update.allocations import physical_vector, domain_checks, encode, decode
from physics_update.radio import allocation_domain, RadioState, rf_report, read_profile
from .setup import METHODS, jobs, counts
from .pipeline import geometry_only, verify_freeze
from .storage import cached, identity, save


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[name] for name in fields)].append(row)
    result = []
    for key, values in sorted(groups.items()):
        passed = [v for v in values if v["passed"]]
        result.append({**dict(zip(fields, key)), "runs": len(values), "passed": len(passed),
                       "communication_passed": sum(v["passed_communication"] for v in values),
                       "rf_passed": sum(v["passed_rf"] for v in values), "pass_rate": len(passed) / len(values),
                       "mean_gated_bob_rate": float(np.mean([v["gated_bob_rate"] for v in values])),
                       "mean_rate_passed": float(np.mean([v["bob_rate"] for v in passed])) if passed else None})
    return result


def load_results(output, signature, plan):
    data = {}
    for role in ("search", "selection", "audit"):
        values = []
        for job in jobs(plan):
            result = cached(output / role / (job["id"] + ".json"), signature)
            if result is None:
                raise ValueError(f"Incomplete {role}: {job['id']}; resume the original run")
            values.append(result)
        data[role] = values
    return data


def verify_and_summarize(runtime, manifest, output, signature):
    plan, expected = manifest["plan"], manifest["counts"]
    data = load_results(output, signature, plan)
    freeze = cached(output / "proposals.json", signature)
    if freeze is None:
        raise ValueError("Missing global candidate freeze")
    verify_freeze(output, signature, freeze["proposals_sha256"])
    frozen = {r["id"]: r for r in freeze["proposals"]}
    if len(frozen) != expected["primary_proposals"] + expected["diagnostic_proposals"]:
        raise ValueError("Wrong size or duplicate IDs in the frozen pool")
    selection_freeze = cached(output / "selection_freeze.json", signature)
    if selection_freeze is None or selection_freeze["selection_sha256"] != identity(data["selection"]):
        raise ValueError("Selection freeze mismatch")
    profile = read_profile()
    pso_runs, evaluations, paired_checks, rf_evaluations = 0, 0, 0, 0
    raw_primary, raw_controls, selected = [], [], []
    source_by_id = {}
    for search in data["search"]:
        job = search["job"]
        c, layout, _ = geometry_only(runtime, job, plan["search_samples"])
        domain, radio = allocation_domain(c, layout, profile), RadioState.from_config(c, layout)
        if search["domain"] != domain.to_dict():
            raise ValueError("Search and verifier computed different scenario intervals")
        if search["bank"]["entropy"][3] != plan["streams"]["search"]:
            raise ValueError("Search used the wrong bank stream")
        if len(search["rows"]) != expected["proposal_family_per_group"]:
            raise ValueError("Unexpected group proposal family size")
        for row in search["rows"]:
            source_by_id[row["id"]] = row
            if row["allocation"] != frozen[row["id"]]["allocation"]:
                raise ValueError("A searched allocation differs from the frozen pool")
            if not row["diagnostic"]:
                y = physical_vector(row["allocation"], c["n_public"])
                if not all(rf_report(radio, y[-1], profile)[1].values()) or not all(domain_checks(y, domain).values()):
                    raise ValueError("A primary proposal violates its deterministic domain/RF")
                np.testing.assert_allclose(decode(encode(y, search["order"], domain), search["order"], domain), y, rtol=0, atol=2e-14)
            if row["budget"]:
                pso_runs += 1
                evaluations += row["objective_evaluations"]
                if row["objective_evaluations"] != row["budget"] or row["bounded_evaluation_counters"]["evaluations"] != row["budget"]:
                    raise ValueError("Incorrect objective evaluation accounting")
                rf_evaluations += row["bounded_evaluation_counters"]["rf_violations"]
                if row["bounded_evaluation_counters"]["domain_violations"]:
                    raise ValueError("Bounded PSO evaluated a domain-invalid particle")
        for pair in plan["seed_pairs"]:
            rows = [r for r in search["rows"] if r["model_seed"] == pair["model_seed"] and r["budget"]]
            if len(rows) != 4 or len({r["base_initial_swarm_sha256"] for r in rows}) != 1:
                raise ValueError("Paired normalized start verification failed")
            cold = [r for r in rows if not r["warm_start_used"]]
            if any(r["actual_initial_swarm_sha256"] != r["base_initial_swarm_sha256"] for r in cold):
                raise ValueError("An unseeded PSO start was silently modified")
            paired_checks += 1
    if pso_runs != expected["planned_pso_runs"] or evaluations != expected["planned_objective_evaluations"] or rf_evaluations:
        raise ValueError("Pilot totals disagree with the declared plan")
    for role in ("selection", "audit"):
        for group in data[role]:
            job = group["job"]
            c, layout, _ = geometry_only(runtime, job, plan[role + "_samples"])
            domain, radio = allocation_domain(c, layout, profile), RadioState.from_config(c, layout)
            expected_ids = {v["id"] for v in freeze["proposals"] if v["job_id"] == job["id"]}
            if len(group["rows"]) != len(expected_ids) or {v["id"] for v in group["rows"]} != expected_ids:
                raise ValueError("Missing or duplicated statistical assessment rows")
            if group["proposals_sha256"] != freeze["proposals_sha256"]:
                raise ValueError("A statistical bank saw a different candidate pool")
            if group["bank"]["entropy"][3] != plan["streams"][role] or group["bank"]["samples"] != plan[role + "_samples"]:
                raise ValueError("Independent bank role/sample count mismatch")
            for row in group["rows"]:
                original = source_by_id[row["id"]]
                if row["allocation_original_id"] != frozen[row["id"]]["allocation"]:
                    raise ValueError("Allocation was repaired after search")
                constants = row["constants"]
                if constants["pool_size"] != expected["proposal_family_per_group"] or constants["alpha_family"] != expected["alpha_per_group_and_role"]:
                    raise ValueError("Statistical family/alpha mismatch")
                expected_constants = runtime.module("validation").family_constants(
                    plan[role + "_samples"], expected["proposal_family_per_group"], job["n_public"],
                    expected["alpha_per_group_and_role"])
                if constants != expected_constants:
                    raise ValueError("Statistical constants do not match the declared sample/family budget")
                powers, flags = rf_report(radio, row["allocation_original_id"][-1], profile)
                if flags != row["rf_checks"] or domain_checks(row["allocation_original_id"], domain) != row["domain_checks"]:
                    raise ValueError("RF/domain flags disagree with direct recomputation")
                for key, value in powers.items():
                    np.testing.assert_allclose(row[key], value, rtol=2e-13, atol=0.)
                np.testing.assert_allclose(row["dep_lower"], max(0., row["dep_empirical"] - constants["dep_subtraction"]), atol=1e-14, rtol=0)
                communication = bool(all(row["point_checks_without_dep"].values()) and all(row["bound_checks_without_dep"].values())
                                     and row["dep_gamma"] >= job["xi"] and row["dep_lower"] >= job["xi"])
                rf = bool(all(row["rf_checks"].values()))
                passed = bool(communication and rf and all(row["domain_checks"].values()))
                if (communication, rf, passed) != (row["passed_communication"], row["passed_rf"], row["passed"]):
                    raise ValueError("Stored physical pass flags disagree with recomputation")
                if row["gated_bob_rate"] != (row["bob_rate"] if passed else 0.):
                    raise ValueError("Incorrect gated-rate accounting")
                if role == "audit":
                    new = {**row, "layout_id": job["layout_id"], "n_public": job["n_public"],
                           "power_dbm": job["power_dbm"], "xi": job["xi"], "pso_seed": original["pso_seed"]}
                    (raw_controls if row["diagnostic"] else raw_primary).append(new)
            if role == "selection":
                eligible = [r for r in group["rows"] if r["method"] == "full_pso" and r["passed"]]
                choice = min(eligible, key=lambda r: (-r["bob_rate"], r["model_seed"], r["id"]))["id"] if eligible else None
                if group["selected_full_pso_id"] != choice or selection_freeze["chosen"][job["id"]] != choice:
                    raise ValueError("Selection rule changed or used audit results")
                selected.append({"job_id": job["id"], "selected_id": choice})
    audit_lookup = {r["id"]: r for r in raw_primary}
    for item in selected:
        item["audit_passed"] = bool(item["selected_id"] is not None and audit_lookup[item["selected_id"]]["passed"])
    all_controls = {r["id"]: r for r in raw_controls}
    projection = []
    for row in raw_primary:
        if row["method"] not in ("mlp_direct", "gnn_direct"):
            continue
        source = source_by_id[row["id"]]
        control_id = row["id"].replace("_direct", "_unprojected")
        control = all_controls[control_id]
        projection.append({"id": row["id"], "method": row["method"], "raw_passed": control["passed"],
                           "projected_passed": row["passed"], "raw_rf_passed": control["passed_rf"],
                           "projected_rf_passed": row["passed_rf"], "s_clipped": source["prediction"]["s_clipped"],
                           "mb_clipped": source["prediction"]["mb_clipped"]})
    summary = {"schema": "integrated_physics_pilot_v1", "completed": True, "mode": plan["mode"],
               "manifest_sha256": signature, "proposals_sha256": freeze["proposals_sha256"],
               "core_source_commit": manifest["core_source_commit"], "layouts": len(plan["cases"]),
               "public_counts": plan["public_counts"], "bank_groups": expected["bank_groups"],
               "new_pso_runs": pso_runs, "objective_evaluations": evaluations,
               "primary_proposals": len(raw_primary), "diagnostic_proposals": len(raw_controls),
               "selection_assessments": sum(len(g["rows"]) for g in data["selection"]),
               "audit_assessments": sum(len(g["rows"]) for g in data["audit"]),
               "proposal_family_per_group": expected["proposal_family_per_group"],
               "alpha_per_group_and_role": expected["alpha_per_group_and_role"],
               "paired_initial_swarm_checks": paired_checks, "all_primary_rf_passed": all(r["passed_rf"] for r in raw_primary),
               "rf_violating_objective_evaluations": rf_evaluations, "new_training_runs": 0, "optimizer_steps": 0,
               "new_production_label_rows": 0, "final_test_used": False,
               "pilot_full_pso_selected": sum(v["selected_id"] is not None for v in selected),
               "pilot_selected_audit_passed": sum(v["audit_passed"] for v in selected),
               "by_method": grouped(raw_primary, ["method", "budget"]),
               "by_k_method": grouped(raw_primary, ["n_public", "method", "budget"]),
               "projection_controls": {"rows": len(projection), "s_clipped": sum(r["s_clipped"] for r in projection),
                                       "mb_clipped": sum(r["mb_clipped"] for r in projection),
                                       "raw_passed": sum(r["raw_passed"] for r in projection),
                                       "projected_passed": sum(r["projected_passed"] for r in projection)},
               "scope": plan["scope"], "timing_scope": "Diagnostic pilot timings include packing/observers and are not deployment latency.",
               "statistical_scope": "Conditional fading bounds for fixed proposal pools; repeated seeds/K share layouts. Four layouts and confounded corner design do not establish population generalization or causal power/DEP effects."}
    checks = {"completed": True, "candidate_freeze_verified": True, "selection_fixed_before_audit": True,
              "all_pass_flags_recomputed": True, "all_allocations_match_freeze": True, "summary_recomputed": True,
              "bounded_pso_rf_and_domain_checks": True, "normalized_swarm_pairing_verified": True,
              "new_normalizer_fits": 0, "optimizer_steps": 0, "final_test_used": False,
              "selected_proposals": selected, "projection_pairs": projection}
    return summary, checks


def write_tables(output, summary):
    fields = ["method", "budget", "runs", "passed", "communication_passed", "rf_passed", "pass_rate", "mean_gated_bob_rate", "mean_rate_passed"]
    with (output / "methods.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary["by_method"])
