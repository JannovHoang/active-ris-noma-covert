"""Check split isolation, complete families, clustered statistics and physics."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from physics_data.design import cases, root_seed
from physics_data.replay import close_values
from physics_select.physics import CachedAssessment, context, entropy
from physics_update.allocations import decode, encode
from physics_update.evaluator import assess_allocation
from physics_update.graph import statistical_graph
from physics_update.radio import allocation_domain
from ..analysis import population
from ..design import counts, ensure_output, jobs, make_plan, validate_final_handoff
from ..io import cached, checked, immutable, load
from ..predict import models_for, predict_one, check_prediction


def fake_row(lid, method, seed, rate, passed):
    return {"layout_id": lid, "scenario_id": f"l{lid}_c0", "method": method, "pso_seed": seed,
            "bob_rate": rate, "gated_bob_rate": rate if passed else 0., "passed": passed,
            "dep_gamma": .95, "dep_lower": .94, "original_dep_target": .9,
            "point_checks_without_dep": {}, "bound_checks_without_dep": {}, "rf_checks": {}, "domain_checks": {},
            "allocation_seconds": .01}


def run_checks(runtime, manifest, inputs):
    class BenchmarkTests(unittest.TestCase):
        def test_reserved_full_counts(self):
            p = make_plan("full"); n = counts(p)
            self.assertEqual(n["layouts"], 40); self.assertEqual(n["bank_groups"], 200)
            self.assertEqual(n["scenarios"], 1600); self.assertEqual(n["planned_pso_runs"], 19200)
            self.assertEqual(n["planned_objective_evaluations"], 10800000)
            self.assertEqual(n["audit_assessments"], 22400); self.assertEqual(n["audit_family_size"], 112)
            self.assertEqual(n["production_fading_banks"], 400)

        def test_diagnostics_never_use_reserved_or_train_layouts(self):
            ids = {j["layout_id"] for j in jobs(make_plan("check"))}
            self.assertEqual(ids, {24000, 24001})
            self.assertFalse(ids & set(range(20000, 22040)))
            self.assertEqual(counts(make_plan("check"))["planned_objective_evaluations"], 1200)

        def test_final_budget_and_reserved_split_cannot_silently_change(self):
            p = make_plan("full")
            sm = checked(runtime.repo / p["selection_path"] / "manifest.json")
            dm = checked(runtime.repo / "datasets/physics_data/full/manifest.json")
            validate_final_handoff(p, sm, dm, manifest["protocol"])
            for key, wrong in (("short_budget", 300), ("full_budget", 900),
                               ("public_counts", [2, 3, 4, 5]), ("test_layouts", {"first_layout": 23000, "layouts": 40})):
                changed = deepcopy(p); changed[key] = wrong
                with self.assertRaises(ValueError):
                    validate_final_handoff(changed, sm, dm, manifest["protocol"])

        def test_same_parameter_cases_across_k_and_new_random_roles(self):
            p = manifest["plan"]; job = jobs(make_plan("check"))[0]
            first = cases(p, root_seed(runtime), job["layout_id"])
            self.assertEqual(first, cases(p, root_seed(runtime), job["layout_id"]))
            self.assertNotEqual(first, cases(p, root_seed(runtime), job["layout_id"] + 1))
            keys = [tuple(entropy(runtime, job, p, role)) for role in ("search", "audit", "initial", "pso")]
            self.assertEqual(len(set(keys)), 4)

        def test_joint_confidence_family_includes_all_methods_and_cases(self):
            n = counts(make_plan("full"))
            self.assertAlmostEqual(n["alpha_per_group"] * n["bank_groups"], .05)
            self.assertEqual(n["audit_family_size"], 8 * (2 + 4 * 3))

        def test_output_cannot_overwrite_training_or_selection(self):
            for name in ("results/physics_train/full", "results/physics_select/full", "results/physics_benchmark"):
                with self.assertRaises(ValueError):
                    ensure_output(runtime.repo, runtime.repo / name)

        def test_corrupt_cache_and_frozen_decision_are_rejected(self):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "freeze.json"
                immutable(path, {"manifest_sha256": "a", "budget": 150}, "a")
                with self.assertRaises(ValueError):
                    immutable(path, {"manifest_sha256": "a", "budget": 300}, "a")
                with self.assertRaises(ValueError):
                    load(path, "b")
                path.write_bytes(b'{}\n')
                with self.assertRaises(ValueError):
                    cached(path, "a")

        def test_bootstrap_retains_layout_clusters_and_psos_do_not_add_layouts(self):
            p = deepcopy(manifest); p["plan"]["bootstrap_repetitions"] = 1000
            rows = [fake_row(lid, method, seed, float(lid), lid == 2)
                    for lid in (1, 2) for method in p["plan"]["methods"]
                    for seed in ([None] if method.endswith("direct") else [101, 202, 303])]
            value = population(rows, p, "diagnostic")
            self.assertEqual(value["layout_clusters"], 2)
            for row in value["methods"]:
                self.assertEqual(row["pass_rate"], .5)
                self.assertEqual(row["mean_gated_bob_rate"], 1.)
                self.assertEqual(row["mean_rate_passed"], 2.)
            for contrast in value["paired_contrasts"]:
                self.assertEqual(contrast["gated_rate_difference_ci95"], [0., 0.])

        def test_all_failed_cases_remain_and_conditional_rate_is_undefined(self):
            p = deepcopy(manifest); p["plan"]["bootstrap_repetitions"] = 1000
            rows = [fake_row(lid, method, None, 4., False) for lid in (1, 2) for method in p["plan"]["methods"]]
            value = population(rows, p, "diagnostic")
            for row in value["methods"]:
                self.assertEqual(row["passed"], 0)
                self.assertEqual(row["mean_gated_bob_rate"], 0.)
                self.assertIsNone(row["mean_rate_passed"])
                self.assertIsNone(row["bootstrap_95_percentile"]["mean_rate_passed"])

        def test_k6_heads_covariance_and_cached_assessment_match_original_core(self):
            p = make_plan("check"); models = models_for(runtime, manifest, inputs)
            diagnostic_jobs = [jobs(p)[0], jobs(p)[-1]]
            for job in diagnostic_jobs:
                p["search_samples"] = 512
                p["streams"]["search"] += 5000
                c, layout, bank, _ = context(runtime, job, p, "search")
                order = runtime.module("channels").public_order(bank).astype(int).tolist()
                case = cases(p, root_seed(runtime), job["layout_id"])[0]
                c["total_dbm"] = case["power_dbm"]
                row = {**case, "scenario_id": job["id"] + "_c00", "n_public": job["n_public"],
                       "graph": statistical_graph(runtime, c, layout, bank, order, case["xi"], manifest["profile"])}
                domain = allocation_domain(c, layout, manifest["profile"])
                scorer = CachedAssessment(runtime, c, layout, bank, order, manifest["profile"])
                for kind in ("gnn", "mlp"):
                    a = predict_one(runtime, models[kind], row, manifest["normalizer"], manifest["protocol"]["selected_models"][kind]["delta"])
                    self.assertEqual(len(a), job["n_public"] + 2)
                    self.assertTrue(all(check_prediction(c, layout, a, manifest["profile"]).values()))
                for z in (np.zeros(job["n_public"] + 1), np.ones(job["n_public"] + 1), np.linspace(.2, .8, job["n_public"] + 1)):
                    a = decode(z, order, domain)
                    np.testing.assert_allclose(decode(encode(a, order, domain), order, domain), a, atol=2e-14, rtol=0)
                    fast = scorer.assess(case, a, 12, .01)
                    original = assess_allocation(runtime, c, layout, bank, order, a, case["xi"], manifest["profile"], 12, .01)
                    close_values(fast, original)
                del bank, scorer

    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(BenchmarkTests))
    if not result.wasSuccessful():
        raise ValueError("Benchmark protocol/physics checks failed")
    return {"successful": True, "tests_run": result.testsRun, "diagnostic_banks": 2,
            "diagnostic_samples_per_bank": 512, "original_core_assessments_compared": 6,
            "reserved_final_layouts_used": False}
