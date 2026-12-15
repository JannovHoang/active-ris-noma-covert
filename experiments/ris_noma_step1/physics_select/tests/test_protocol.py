"""Meaningful protocol, corruption, paired RNG and core-physics parity tests."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from physics_update.allocations import decode, encode
from physics_update.evaluator import assess_allocation
from physics_update.radio import allocation_domain, RadioState, rf_report
from physics_data.replay import close_values
from ..analysis import budget_decision, model_key
from ..design import ensure_output, make_plan, role_alpha, role_family
from ..io import cached, immutable, load, save
from ..physics import CachedAssessment, context, entropy
from ..proposals import calibrated, order_of


def metric(sid, method, budget, rate=4., passed=True):
    return {"scenario_id": sid, "method": method, "budget": budget, "passed": passed,
            "bob_rate": rate, "gated_bob_rate": rate if passed else 0., "dep_gamma": .95,
            "dep_lower": .94, "original_dep_target": .9, "point_checks_without_dep": {},
            "bound_checks_without_dep": {}, "rf_checks": {}, "domain_checks": {}}


def run_checks(runtime, manifest, inputs):
    class ProtocolTests(unittest.TestCase):
        def test_finite_pool_and_sample_budget(self):
            p = make_plan("full")
            self.assertEqual(2 * len(p["model_seeds"]) * len(p["checkpoint_names"]) * len(p["deltas"]), 108)
            self.assertEqual(sum(p["alpha_roles"].values()), .05)
            self.assertEqual(128 * 3 * (p["full_budget"] + 3 * sum(p["short_budgets"])), 1728000)
            self.assertEqual(128 * 3 * (1 + 3 * len(p["short_budgets"])), 3840)

        def test_confidence_families_and_alpha(self):
            g = manifest["counts"]["validation_groups"]
            self.assertAlmostEqual(role_alpha(manifest, "selection") * g, manifest["plan"]["alpha_roles"]["selection"])
            self.assertEqual(role_family(manifest, "selection"), manifest["cases_per_group"] * manifest["counts"]["model_variants"])
            self.assertEqual(role_family(manifest, "audit"), manifest["cases_per_group"] * (2 + 4 * len(manifest["plan"]["pso_seeds"])))

        def test_model_ranking_prioritizes_feasibility(self):
            base = dict(passed=500, mean_gated_bob_rate=4., validation_weighted_loss=.001, epoch=100, seed=7, delta=0., variant_id="a")
            faster_but_fails = dict(base, passed=499, mean_gated_bob_rate=5., validation_weighted_loss=.0001)
            self.assertLess(model_key(base), model_key(faster_but_fails))
            self.assertLess(model_key(dict(base, epoch=20)), model_key(base))

        def test_common_budget_requires_both_hybrids(self):
            p = make_plan("full")
            rows = [metric(str(i), "full_pso", 1800) for i in range(2)]
            for budget in p["short_budgets"]:
                for method in ("gnn_short_pso", "mlp_short_pso", "random_short_pso"):
                    rate = 3.8 if budget == 150 and method == "mlp_short_pso" else 4.
                    rows += [metric(str(i), method, budget, rate) for i in range(2)]
            d = budget_decision(p, rows)
            self.assertEqual(d["chosen_short_budget"], 300)
            self.assertTrue(d["retention_target_met"])

        def test_budget_fallback_is_explicit(self):
            p = make_plan("full")
            rows = [metric("a", "full_pso", 1800)]
            rows += [metric("a", method, budget, 3.) for budget in p["short_budgets"]
                     for method in ("gnn_short_pso", "mlp_short_pso", "random_short_pso")]
            d = budget_decision(p, rows)
            self.assertEqual(d["chosen_short_budget"], 450)
            self.assertFalse(d["retention_target_met"])
            for r in rows:
                if r["method"] == "full_pso":
                    r.update(passed=False, gated_bob_rate=0.)
            self.assertFalse(budget_decision(p, rows)["reference_informative"])

        def test_null_labels_and_validation_coverage(self):
            self.assertTrue(all(r["split"] == "validation" for r in inputs["rows"]))
            self.assertTrue(all(21000 <= r["layout_id"] <= 21015 for r in inputs["rows"]))
            if manifest["plan"]["mode"] == "full":
                self.assertEqual(len(inputs["rows"]), 512)
                self.assertEqual(sum(not r["label_available"] for r in inputs["rows"]), 4)

        def test_role_and_pso_rng_pairing(self):
            job = manifest["groups"][0]
            p = manifest["plan"]
            keys = [tuple(entropy(runtime, job, p, role)) for role in p["streams"]]
            self.assertEqual(len(set(keys)), 6)
            a = entropy(runtime, job, p, "initial", 101, 0)
            b = entropy(runtime, job, p, "initial", 101, 1)
            self.assertNotEqual(a, b)
            rng = lambda: np.random.default_rng(np.random.SeedSequence(a)).uniform(size=(30, job["n_public"] + 1))
            np.testing.assert_array_equal(rng(), rng())

        def test_corrupt_receipt_and_choice_freeze(self):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "frozen.json"
                value = {"manifest_sha256": "a", "choice": 1}
                immutable(path, value, "a")
                self.assertEqual(load(path, "a"), value)
                with self.assertRaises(ValueError):
                    immutable(path, dict(value, choice=2), "a")
                with self.assertRaises(ValueError):
                    load(path, "b")
                path.write_text('{"choice": 9}\n')
                with self.assertRaises(ValueError):
                    cached(path, "a")

        def test_output_cannot_overwrite_old_results(self):
            with self.assertRaises(ValueError):
                ensure_output(runtime.repo, runtime.repo / "results/physics_train/full")
            with self.assertRaises(ValueError):
                ensure_output(runtime.repo, runtime.repo / "results/physics_select")

        def test_calibration_and_cached_physics_match_core(self):
            jobs = [manifest["groups"][0], manifest["groups"][-1]]
            for job in jobs:
                row = inputs["by_group"][job["id"]][0]
                p = deepcopy(manifest["plan"])
                p["selection_samples"] = 512
                p["streams"]["selection"] += 5000
                c, layout, bank, _ = context(runtime, job, p, "selection")
                c["total_dbm"] = row["power_dbm"]
                order = order_of(row)
                domain = allocation_domain(c, layout, manifest["profile"])
                scorer = CachedAssessment(runtime, c, layout, bank, order, manifest["profile"])
                for z in (np.linspace(.2, .8, job["n_public"] + 1), np.zeros(job["n_public"] + 1), np.ones(job["n_public"] + 1)):
                    a = decode(z, order, domain)
                    np.testing.assert_allclose(decode(encode(a, order, domain), order, domain), a, atol=2e-14, rtol=0)
                    changed = np.asarray(calibrated(a, .01, [[domain.mb.lower, domain.mb.upper], [domain.s.lower, domain.s.upper]]))
                    self.assertAlmostEqual(changed[:-1].sum(), 1.)
                    self.assertEqual(changed[-1], a[-1])
                    self.assertGreaterEqual(changed[0], domain.mb.lower)
                    self.assertTrue(all(rf_report(RadioState.from_config(c, layout), changed[-1], manifest["profile"])[1].values()))
                    full = assess_allocation(runtime, c, layout, bank, order, changed, row["xi"], manifest["profile"], 8, .01)
                    fast = scorer.assess(row, changed, 8, .01)
                    close_values(fast, full)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests)
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        raise ValueError("Physical selection protocol checks failed")
    return {"successful": True, "tests_run": result.testsRun, "diagnostic_banks": 2,
            "diagnostic_bank_samples": 512, "cached_assessments_compared_to_original_core": 6,
            "scope": "Protocol and simulator parity diagnostics, not final-test data or additional PSO/training runs."}
