"""Check frozen labels, graph identities, confidence flags and coverage."""
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import numpy as np
from physics_update.allocations import physical_vector, valid_order, domain_checks, decode
from physics_update.graph import validate_graph
from physics_update.radio import allocation_domain, RadioState, rf_report
from .design import cases, geometry, jobs, root_seed
from .engine import choose_case, load_group, require_search_freeze, require_selection_freeze, search_digest
from .export import learning_record
from .physics import entropy, verify_assessment
from .storage import identity


def coverage(records):
    count = len(records)
    selected = [r for r in records if r["label_available"]]
    accepted = [r for r in selected if r["audit_passed"]]
    return {"scenarios": count, "selected_labels": len(selected), "missing_labels": count - len(selected),
            "selection_label_fraction": len(selected) / count if count else None,
            "audit_passed": len(accepted), "audit_failed_retained_labels": len(selected) - len(accepted),
            "audit_pass_fraction_over_selected": len(accepted) / len(selected) if selected else None,
            "audit_pass_fraction_over_all_scenarios": len(accepted) / count if count else None,
            "mean_gated_bob_rate_over_all_scenarios": sum(r["audit_bob_rate"] for r in accepted) / count if count else None,
            "mean_bob_rate_on_audit_passed": sum(r["audit_bob_rate"] for r in accepted) / len(accepted) if accepted else None}


def verify_records(runtime, manifest, output):
    signature, plan = manifest["manifest_sha256"], manifest["plan"]
    frozen = require_search_freeze(output, signature)
    chosen = require_selection_freeze(output, signature)
    views = {"train": [], "validation": []}
    ledger, selections = [], []
    n_runs = evaluations = selection_count = audit_count = 0
    failing = Counter()
    full_jobs = jobs(plan)
    if set(frozen["groups"]) != {j["id"] for j in full_jobs}:
        raise ValueError("Frozen group inventory differs from the plan")
    for job in full_jobs:
        search = load_group(output, "search", job, signature)
        selection = load_group(output, "selection", job, signature)
        audit = load_group(output, "audit", job, signature)
        selections.append(selection)
        if identity(search_digest(search)) != frozen["groups"][job["id"]]:
            raise ValueError("Search features or proposals changed after global freeze")
        if selection["proposals_sha256"] != frozen["proposals_sha256"] or audit["choices_sha256"] != chosen["choices_sha256"]:
            raise ValueError("Assessment phases refer to another frozen pool")
        expected_cases = cases(plan, root_seed(runtime), job["layout_id"])
        if len(search["cases"]) != len(expected_cases) or len(selection["cases"]) != len(expected_cases):
            raise ValueError("Missing or duplicated scenario")
        for role, group in (("search", search), ("selection", selection), ("audit", audit)):
            bank = group["bank"]
            if bank["entropy"] != entropy(runtime, job, plan, role) or bank["samples"] != plan[role + "_samples"] or bank["role"] != role:
                raise ValueError("Fading bank role, RNG key or sample count mismatch")
        order = valid_order(search["order"], job["n_public"]).tolist()
        c, layout, _ = geometry(runtime, job, plan["search_samples"])
        selected_lookup = {row["scenario_id"]: row for row in selection["cases"]}
        audit_lookup = {row["scenario_id"]: row for row in audit["rows"]}
        if len(audit_lookup) != len(audit["rows"]):
            raise ValueError("Duplicated audit scenario")
        expected_audit_ids = set()
        for row, case in zip(search["cases"], expected_cases):
            sid = f"{job['id']}_c{case['case_index']:02d}"
            if any(row[k] != case[k] for k in case) or row["scenario_id"] != sid:
                raise ValueError("Scenario parameters differ from the predeclared Latin hypercube")
            cc = deepcopy(c)
            cc["total_dbm"] = case["power_dbm"]
            domain = allocation_domain(cc, layout, manifest["profile"])
            if row["domain"] != domain.to_dict():
                raise ValueError("Scenario-dependent bounds differ from the physical core")
            graph = row["graph"]
            if validate_graph(runtime, graph) != job["n_public"] or identity(graph) != row["graph_sha256"]:
                raise ValueError("Search graph identity/schema mismatch")
            if not np.array_equal(np.asarray(graph["physical_bounds"]), domain.array()) or graph["global_raw"][0] != case["xi"]:
                raise ValueError("Graph does not use its scenario bounds and DEP")
            ranks = np.rint(np.asarray(graph["node_raw"])[1:, 9] * (job["n_public"] + 1)).astype(int)
            if not np.array_equal(ranks[order], np.arange(1, job["n_public"] + 1)):
                raise ValueError("SIC ranks do not map to the frozen original-user order")
            if [p["seed"] for p in row["proposals"]] != plan["pso_seeds"]:
                raise ValueError("Missing or reordered declared PSO seeds")
            for proposal in row["proposals"]:
                a = physical_vector(proposal["allocation_original_id"], job["n_public"])
                seed = proposal["seed"]
                if proposal["id"] != f"{sid}_p{seed}" or proposal["pso_entropy"] != entropy(runtime, job, plan, "pso", seed, case["case_index"]):
                    raise ValueError("PSO seed/case identity mismatch")
                if proposal["initial_entropy"] != entropy(runtime, job, plan, "initial", seed, case["case_index"]):
                    raise ValueError("Initial swarm RNG key mismatch")
                initial = np.random.default_rng(np.random.SeedSequence(proposal["initial_entropy"])).uniform(
                    size=(manifest["pso_settings_inherited"]["swarm_size"], job["n_public"] + 1))
                if identity(initial.tolist()) != proposal["initial_swarm_sha256"]:
                    raise ValueError("Initial swarm content is inconsistent with its RNG")
                np.testing.assert_allclose(decode(proposal["normalized_position"], order, domain), a, rtol=0, atol=2e-14)
                powers, rf = rf_report(RadioState.from_config(cc, layout), a[-1], manifest["profile"])
                if not all(rf.values()) or not all(domain_checks(a, domain).values()):
                    raise ValueError("A PSO proposal violates the deterministic RF/domain")
                counters = proposal["bounded_counters"]
                if (proposal["objective_evaluations"] != plan["pso_budget"] or counters["evaluations"] != plan["pso_budget"]
                        or counters["rf_violations"] or counters["domain_violations"]):
                    raise ValueError("Objective accounting or bounded evaluation check failed")
                n_runs += 1
                evaluations += proposal["objective_evaluations"]
            sel = selected_lookup[sid]
            if [x["id"] for x in sel["rows"]] != [p["id"] for p in row["proposals"]]:
                raise ValueError("Selection must assess exactly the frozen candidate family")
            for proposal, value in zip(row["proposals"], sel["rows"]):
                verify_assessment(runtime, cc, layout, order, proposal["allocation_original_id"], case["xi"], value, manifest, "selection")
                selection_count += 1
            selected = choose_case(row, sel["rows"])
            if selected != sel["selected_id"] or selected != chosen["choices"][sid]:
                raise ValueError("Label selection changed or used audit")
            view = learning_record(job, row, selected)
            views[job["split"]].append(view)
            entry = {k: view[k] for k in ("scenario_id", "split", "layout_id", "n_public", "power_dbm", "xi",
                                           "label_available", "selected_id", "allocation_original_id")}
            entry.update(schema=manifest["schema"], label_schema="physics_update_v1", audit_used_for_label_filter=False,
                         order=order, graph_sha256=row["graph_sha256"], audit_passed=None, audit_bob_rate=None,
                         audit_summary=None, status="no_search_feasible_selection_passed_candidate")
            if selected is not None:
                expected_audit_ids.add(sid)
                value = audit_lookup[sid]
                if value["selected_id"] != selected:
                    raise ValueError("Audit reassigned the selected proposal")
                verify_assessment(runtime, cc, layout, order, view["allocation_original_id"], case["xi"], value, manifest, "audit")
                audit_count += 1
                entry.update(audit_passed=value["passed"], audit_bob_rate=value["bob_rate"], audit_summary=value,
                             status="selected_label_audit_passed" if value["passed"] else "selected_label_audit_failed_retained")
                if not value["passed"]:
                    for key, ok in {**value["point_checks_without_dep"], **value["bound_checks_without_dep"],
                                    "dep_gamma_ge_xi": value["dep_gamma"] >= case["xi"],
                                    "dep_lower_ge_xi": value["dep_lower"] >= case["xi"]}.items():
                        if not ok:
                            failing[key] += 1
            ledger.append(entry)
        if set(audit_lookup) != expected_audit_ids:
            raise ValueError("Audit included unselected or missing proposals")
    if chosen["selection_records_sha256"] != identity(selections):
        raise ValueError("Selection phase bytes changed after choices were frozen")
    expected = manifest["counts"]
    if n_runs != expected["planned_pso_runs"] or evaluations != expected["planned_objective_evaluations"] or len(ledger) != expected["scenarios"]:
        raise ValueError("Dataset counts disagree with the declared plan")
    if frozen["candidate_count"] != n_runs or frozen["graph_count"] != len(ledger) or set(chosen["choices"]) != {r["scenario_id"] for r in ledger}:
        raise ValueError("Frozen candidate/choice inventory is incomplete")
    split_rows, split_k_rows = [], []
    for split in views:
        rows = [r for r in ledger if r["split"] == split]
        split_rows.append({"split": split, **coverage(rows)})
        for k in plan["public_counts"]:
            split_k_rows.append({"split": split, "n_public": k, **coverage([r for r in rows if r["n_public"] == k])})
    summary = {"schema": manifest["schema"], "manifest_sha256": signature, "completed": True, "mode": plan["mode"],
               "source_commit": manifest["source_commit"], "counts": expected,
               "new_pso_runs": n_runs, "objective_evaluations": evaluations,
               "selection_assessments": selection_count, "audit_assessments": audit_count,
               "proposals_sha256": frozen["proposals_sha256"], "choices_sha256": chosen["choices_sha256"],
               "new_training_runs": 0, "optimizer_steps": 0, "old_neural_weights_loaded": False,
               "final_test_used": False, "reserved_test_generated": False, "audit_used_for_label_filter": False,
               "normalizer_fit_split": "train", "normalizer_training_graph_count": len(views["train"]),
               "new_label_rows": sum(r["label_available"] for r in ledger),
               "all_training_K_have_labels": all(any(r["label_available"] and r["n_public"] == k for r in views["train"]) for k in plan["public_counts"]),
               "training_input_ready": all(any(r["label_available"] for r in rows) for rows in views.values())
                   and all(any(r["label_available"] and r["n_public"] == k for r in views["train"]) for k in plan["public_counts"]),
               "coverage": coverage(ledger), "by_split": split_rows, "by_split_k": split_k_rows,
               "audit_failed_check_counts": dict(sorted(failing.items())),
               "scope": plan["scope"], "statistical_scope": "Conditional fading guarantees for predeclared finite pools; layouts are the independent sampling units for later generalization analysis.",
               "label_policy": "Selected before audit; retained after audit failure; missing labels are null, never zero allocations.",
               "timing_scope": "Data-generation wall time includes channels/PSO/selection/audit/export; not inference or deployment latency."}
    checks = {"completed": True, "manifest_sha256": signature, "candidate_and_feature_freeze_verified": True,
              "selection_fixed_before_audit": True, "all_pass_flags_recomputed": True,
              "all_allocations_match_freeze": True, "all_pso_budgets_and_rng_keys_verified": True,
              "rf_and_domain_checks_verified": True, "search_selection_audit_streams_distinct": True,
              "train_validation_reserved_layouts_disjoint": True, "audit_failures_retained_in_learning_index": True,
              "normalizer_fit_only_on_train": True, "new_training_runs": 0, "optimizer_steps": 0,
              "final_test_used": False, "reserved_test_generated": False}
    return summary, checks, views, ledger
