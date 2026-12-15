"""Recompute saved decisions, frozen predictions, RNG and cost identities."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from physics_data.design import cases, geometry, root_seed
from physics_data.physics import verify_assessment
from physics_data.replay import close_values
from physics_select.physics import CachedAssessment, context, entropy
from physics_select.proposals import order_of
from physics_update.allocations import decode, encode
from physics_update.graph import validate_graph
from physics_update.moments import PairedMoments, willie_gamma
from physics_update.radio import allocation_domain
from .analysis import summarize
from .engine import frozen_search
from .io import identity, load, verify_inventory
from .predict import models_for, predict_one, check_prediction


def verify_all(runtime, manifest, inputs, output, complete=True, notify=print):
    root, sig, p = Path(output), manifest["manifest_sha256"], manifest["plan"]
    if complete:
        verify_inventory(root, sig)
    models = models_for(runtime, manifest, inputs)
    predictions = total = psos = 0
    for index, job in enumerate(manifest["groups"], 1):
        frozen, source = frozen_search(manifest, output, job)
        expected_cases = cases(p, root_seed(runtime), job["layout_id"])
        if source["job"] != job or source["bank"]["entropy"] != entropy(runtime, job, p, "search") or source["bank"]["samples"] != p["search_samples"]:
            raise ValueError("Search job/bank differs from plan")
        if len(source["cases"]) != len(expected_cases) or source["neural_warmup_calls"] != 2:
            raise ValueError("Input case/warmup inventory differs")
        c, layout, _ = geometry(runtime, job, p["audit_samples"])
        audit = load(root / "audit" / (job["id"] + ".json"), sig)
        if (audit["job"] != job or audit["bank"]["entropy"] != entropy(runtime, job, p, "audit")
                or audit["bank"]["samples"] != p["audit_samples"]
                or audit["search_freeze_sha256"] != frozen["search_freeze_sha256"]):
            raise ValueError("Audit bank/freeze differs from plan")
        actual = {r["id"]: r for r in audit["rows"]}
        if len(actual) != len(audit["rows"]):
            raise ValueError("Duplicate final audit row")
        required_ids = set()
        for row, expected in zip(source["cases"], expected_cases):
            sid = f"{job['id']}_c{expected['case_index']:02d}"
            if (row["scenario_id"] != sid or row["power_dbm"] != expected["power_dbm"] or row["xi"] != expected["xi"]
                    or row["split"] != job["split"] or row["layout_id"] != job["layout_id"] or row["n_public"] != job["n_public"]
                    or row["graph_sha256"] != identity(row["graph"]) or validate_graph(runtime, row["graph"]) != job["n_public"]
                    or order_of(row) != source["order"]):
                raise ValueError("Frozen graph/scenario/SIC identity changed")
            cc = deepcopy(c); cc["total_dbm"] = row["power_dbm"]
            domain = allocation_domain(cc, layout, manifest["profile"])
            np.testing.assert_allclose(row["graph"]["physical_bounds"], domain.array(), rtol=2e-13, atol=2e-14)
            proposals = {r["id"]: r for r in row["rows"]}
            expected_keys = {f"{sid}_{kind}_direct" for kind in ("gnn", "mlp")}
            expected_keys |= {f"{sid}_{method}_p{seed}_b{p['full_budget'] if method == 'full_pso' else p['short_budget']}"
                              for seed in p["pso_seeds"] for method in ("full_pso", "random_short_pso", "gnn_short_pso", "mlp_short_pso")}
            if len(proposals) != len(row["rows"]) or set(proposals) != expected_keys:
                raise ValueError("Final method/seed family is incomplete")
            for kind in ("gnn", "mlp"):
                proposal = proposals[f"{sid}_{kind}_direct"]
                a = predict_one(runtime, models[kind], row, manifest["normalizer"], manifest["protocol"]["selected_models"][kind]["delta"])
                np.testing.assert_allclose(a, proposal["allocation_original_id"], rtol=2e-12, atol=2e-14)
                if proposal["pso_seed"] is not None or proposal["budget"] != 0:
                    raise ValueError("Direct inference cannot have a PSO seed/budget")
                predictions += 1
            for key, proposal in proposals.items():
                required_ids.add(key)
                check_prediction(cc, layout, proposal["allocation_original_id"], manifest["profile"])
                if proposal["pso_seed"] is not None:
                    seed, budget = proposal["pso_seed"], proposal["budget"]
                    if budget != (p["full_budget"] if proposal["method"] == "full_pso" else p["short_budget"]):
                        raise ValueError("Final PSO budget changed")
                    initial_key = entropy(runtime, job, p, "initial", seed, expected["case_index"])
                    motion_key = entropy(runtime, job, p, "pso", seed, expected["case_index"])
                    initial = np.random.default_rng(np.random.SeedSequence(initial_key)).uniform(size=(30, job["n_public"] + 1))
                    if identity(initial.tolist()) != proposal["paired_random_swarm_sha256"]:
                        raise ValueError("Paired random swarm differs")
                    hybrid = proposal["method"].startswith(("gnn_", "mlp_"))
                    if hybrid:
                        warm = proposals[f"{sid}_{proposal['method'][:3]}_direct"]["allocation_original_id"]
                        initial[0] = encode(warm, source["order"], domain)
                    if (identity(initial.tolist()) != proposal["initial_swarm_sha256"] or proposal["initial_entropy"] != initial_key
                            or proposal["motion_entropy"] != motion_key or proposal["warm_start"] != hybrid
                            or proposal["objective_evaluations"] != budget
                            or proposal["bounded_counters"] != {"evaluations": budget, "rf_violations": 0, "domain_violations": 0}
                            or len(proposal["history"]) != budget // 30
                            or proposal["history"][-1]["evaluations"] != budget):
                        raise ValueError("PSO trace, warm start or evaluation receipt differs")
                    np.testing.assert_allclose(decode(proposal["normalized_position"], source["order"], domain),
                                               proposal["allocation_original_id"], rtol=0, atol=2e-14)
                    psos += 1
                value = actual[key]
                if (value["scenario_id"] != sid or any(value[f] != proposal[f] for f in ("method", "pso_seed", "budget", "allocation_seconds"))
                        or not np.isfinite(value["allocation_seconds"]) or value["allocation_seconds"] < 0):
                    raise ValueError("Audit method or timing identity changed")
                adapter = {"profile": manifest["profile"], "plan": {"audit_samples": p["audit_samples"]},
                           "counts": {"audit_family_size": manifest["counts"]["audit_family_size"],
                                      "alpha_per_group_and_role": manifest["counts"]["alpha_per_group"]}}
                verify_assessment(runtime, cc, layout, source["order"], proposal["allocation_original_id"], row["xi"], value, adapter, "audit")
                moments = value["gamma_moments"]
                if moments["model"] != "full_paired_covariance_gamma_approximation" or moments["sample_count"] != p["audit_samples"]:
                    raise ValueError("Full-covariance Gamma audit model changed")
                paired = PairedMoments(np.asarray(moments["xy_mean"]), np.asarray(moments["xy_covariance"]), moments["ddof"], moments["sample_count"])
                optimum, recomputed = willie_gamma(cc, layout, value, proposal["allocation_original_id"][0], paired, runtime.module("dep"))
                close_values(recomputed, moments)
                np.testing.assert_allclose(optimum["dep_min"], value["dep_gamma"], rtol=2e-12, atol=2e-14)
                total += 1
        if set(actual) != required_ids:
            raise ValueError("Audit row family differs from frozen allocations")
        notify(f"Verify {index}/{len(manifest['groups'])}: {job['id']}", flush=True)
    if complete and summarize(manifest, output) != load(root / "summary.json", sig):
        raise ValueError("Final tables differ from saved assessments")
    return {"manifest_sha256": sig, "completed": True, "assessment_rows_verified": total,
            "direct_predictions_replayed": predictions, "pso_receipts_verified": psos,
            "full_covariance_gamma_recomputed_from_saved_moments": True,
            "all_statistical_decisions_recomputed": True, "new_pso_runs": 0, "new_training_runs": 0,
            "new_fading_bank_generations": 0, "test_used_for_selection": False,
            "final_test_used": p["mode"] == "full"}


def replay(runtime, manifest, output):
    p, sig, root = manifest["plan"], manifest["manifest_sha256"], Path(output)
    fixed = [manifest["groups"][0], manifest["groups"][-1]]
    total = 0
    for job in fixed:
        _, source = frozen_search(manifest, output, job)
        c, layout, bank, _ = context(runtime, job, p, "audit")
        scorer = CachedAssessment(runtime, c, layout, bank, source["order"], manifest["profile"])
        saved = load(root / "audit" / (job["id"] + ".json"), sig)
        expected = {r["id"]: r for r in saved["rows"]}
        for case in source["cases"]:
            for proposal in case["rows"]:
                metadata = {k: proposal[k] for k in ("id", "method", "pso_seed", "budget", "allocation_seconds")}
                actual = {"scenario_id": case["scenario_id"], **metadata,
                          **scorer.assess(case, proposal["allocation_original_id"], manifest["counts"]["audit_family_size"],
                                         manifest["counts"]["alpha_per_group"])}
                close_values(actual, expected[proposal["id"]]); total += 1
        del bank, scorer
    return {"manifest_sha256": sig, "completed": True, "group_ids": [j["id"] for j in fixed],
            "audit_rows_recomputed": total, "replayed_fading_banks": 2,
            "new_pso_runs": 0, "new_training_runs": 0, "test_used_for_selection": False,
            "final_test_used": p["mode"] == "full",
            "scope": "Replay of two predeclared saved audit streams, not new independent acceptance data."}
