"""Check frozen inference, explicit cap projection and paired warm-start PSO."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
import numpy as np
import compare_hybrid as hybrid

ARGS = None


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bounds, cls.pilot, cls.helper = hybrid.dependencies(ARGS.bounds_tools, ARGS.covariance_tools)
        values = hybrid.preflight(cls.bounds, cls.pilot, cls.helper, ARGS.development,
            hybrid.HERE / "hybrid_plan.json", "full")
        cls.dev, _, cls.archive, cls.plan, cls.modules, cls.refs, cls.models, _, cls.specs, _, cls.info = values
        cls.before = cls.helper.inventory(cls.dev)
        cls.context = {}
        jobs = hybrid.jobs_for(cls.plan)
        # Bank nho chi de test; pilot van giu nguyen search10k va audit100k.
        for k in (2, 6):
            spec = next(s for s in cls.specs if s["n_public"] == k)
            c, layout, bank, _ = cls.pilot.generate_bank(cls.dev, cls.archive, cls.modules,
                jobs[spec["job_id"]], 128, [7, spec["layout_id"], k, 71981])
            order = cls.modules["channels"].public_order(bank)
            cls.context[k] = (dict(c, total_dbm=spec["power_dbm"]), layout, bank, order)

    @classmethod
    def tearDownClass(cls):
        if cls.before != cls.helper.inventory(cls.dev):
            raise AssertionError("Tests modified the original development/checkpoint files")

    def objective(self, k, domain="legacy"):
        c, layout, bank, order = self.context[k]
        cfg, caps = self.bounds.domain_config(c, domain, .01)
        base = self.pilot.make_objective(self.modules, cfg, layout, bank, order, .01, "with_covariance")
        return self.bounds.LoggedObjective(base, caps, 30)

    def test_full_design_counts(self):
        self.assertEqual((self.info["planned_pso_runs"], self.info["planned_direct_rows"],
            self.info["planned_physical_rows"], self.info["planned_objective_evaluations"],
            self.info["planned_domain_pairs"]), (1440, 720, 2160, 810000, 1080))
        self.assertEqual(self.info["layouts"], 12)
        self.assertFalse(self.info["final_test_used"])

    def test_quick_counts_and_independent_audit(self):
        spec_count, rep_count = 5, 1
        self.assertEqual(spec_count * rep_count * 2 * 4, 40)
        self.assertEqual(spec_count * rep_count * 2 * (1800 + 3 * 150), 22500)
        self.assertNotEqual(self.plan["streams"]["audit_quick"], self.plan["streams"]["audit_full"])

    def test_projecting_an_in_range_prediction_is_identity(self):
        c = self.context[6][0]
        y = np.r_[.2, np.asarray([.03, .07, .11, .13, .19, .27]), .42]
        result, changed = hybrid.project_cap(y, .4296280344645427, self.modules["core"], c["bounds"])
        self.assertFalse(changed)
        np.testing.assert_array_equal(result, y)
        self.assertIsNot(result, y)

    def test_projection_preserves_public_ratios_s_and_simplex(self):
        c = self.context[6][0]
        y = np.r_[.48, np.arange(1, 7) / 21 * .52, .7]
        cap = self.bounds.bob_cap(c)["upper"]
        result, changed = hybrid.project_cap(y, cap, self.modules["core"], c["bounds"])
        self.assertTrue(changed)
        self.assertEqual(result[0], cap)
        self.assertEqual(result[-1], y[-1])
        self.assertAlmostEqual(result[:-1].sum(), 1.)
        np.testing.assert_allclose(result[1:-1] / result[1:-1].sum(), y[1:-1] / y[1:-1].sum(), atol=1e-14, rtol=0)
        self.assertEqual(y[0], .48)

    def test_original_delta_correction_is_preserved(self):
        c = self.context[2][0]
        y = np.array([.2, .3, .5, .6])
        corrected = self.modules["saved_physics"].corrected(y, .005, c["bounds"])
        self.assertAlmostEqual(corrected[0], .195)
        np.testing.assert_allclose(corrected[1:-1], y[1:-1] * .805 / .8, atol=1e-14, rtol=0)
        self.assertEqual(corrected[-1], .6)

    def test_frozen_graph_keeps_original_bound_features(self):
        c, layout, bank, order = self.context[6]
        before = deepcopy(c)
        graph = self.modules["graph"].statistical_graph(c, layout, bank, order, .9)
        self.assertEqual(graph["global_raw"][12], .49)
        self.assertEqual(graph["n_public"], 6)
        self.assertEqual(len(graph["node_raw"]), 7)
        self.assertEqual(c, before)

    def test_frozen_networks_reproduce_saved_direct_predictions(self):
        archive = hybrid.read(self.dev / "search/validation_l004000_k2.json")
        item = archive["graphs"][0]
        for name, network in self.models.items():
            ref = self.refs[name]
            raw = self.modules["neural"].predict(network, [item["graph"]], ref["normalization"])[0]
            result = self.modules["saved_physics"].corrected(raw, ref["delta"], {"mb": [.05, .49], "s": [.05, .95]})
            old = next(r for r in archive["rows"] if r["case_index"] == item["case_index"]
                and r["method"] == ref["kind"] + "_direct" and r["replicate"] == ref["seed"])
            # Torch float32 co the khac nhe giua backend CPU; khong doi nhan cu.
            np.testing.assert_allclose(result, old["allocation"], atol=1e-6, rtol=0)

    def test_inference_does_not_change_weights_or_training_mode(self):
        c, layout, bank, order = self.context[2]
        graph = self.modules["graph"].statistical_graph(c, layout, bank, order, .9)
        network = self.models["gnn_s7"]
        before = {k: v.clone() for k, v in network.state_dict().items()}
        self.modules["neural"].predict(network, [graph], self.refs["gnn_s7"]["normalization"])
        self.assertFalse(network.training)
        for k, v in network.state_dict().items():
            self.assertTrue(self.modules["torch"].equal(before[k], v))

    def test_random_observer_matches_existing_pilot(self):
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        entropy = [7, 8200, 2, 71983]
        a, _, _, _, _ = hybrid.run_observed(self.modules, self.objective(2), .8, settings, entropy)
        b, _, _, _ = self.pilot.run_one(self.modules, self.objective(2), .8, settings, entropy)
        np.testing.assert_array_equal(a.position, b.position)
        self.assertEqual(a.outcome, b.outcome)
        self.assertEqual(a.history, b.history)

    def test_warm_observer_matches_original_optimizer(self):
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        entropy, initial = [7, 8200, 2, 71983], np.array([[.3, .4, .6]])
        a, _, _, swarm, _ = hybrid.run_observed(self.modules, self.objective(2), .8, settings, entropy, initial)
        objective = self.objective(2)
        b = self.modules["pso"].optimize(lambda z: objective.evaluate(z, .8), 3, settings,
            np.random.default_rng(np.random.SeedSequence(entropy)), initial_positions=initial)
        np.testing.assert_array_equal(a.position, b.position)
        np.testing.assert_array_equal(swarm[0], initial[0])
        self.assertEqual(a.outcome, b.outcome)
        self.assertEqual(a.history, b.history)

    def test_warm_start_replaces_only_particle_zero(self):
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        entropy = [7, 8200, 2, 71983]
        _, _, _, random_swarm, _ = hybrid.run_observed(self.modules, self.objective(2), .8, settings, entropy)
        _, _, _, warm_swarm, _ = hybrid.run_observed(self.modules, self.objective(2), .8, settings, entropy, np.array([[.3, .4, .6]]))
        np.testing.assert_array_equal(random_swarm[1:], warm_swarm[1:])
        self.assertFalse(np.array_equal(random_swarm[0], warm_swarm[0]))

    def test_nonbinding_domain_controls_are_exact(self):
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        entropy = [7, 8200, 2, 71983]
        a, ta, ha, _, _ = hybrid.run_observed(self.modules, self.objective(2), .8, settings, entropy)
        b, tb, hb, _, _ = hybrid.run_observed(self.modules, self.objective(2, "qos_bound"), .8, settings, entropy)
        np.testing.assert_array_equal(a.position, b.position)
        self.assertEqual(ta, tb)
        self.assertEqual(ha, hb)

    def test_same_candidate_has_same_objective_in_both_domains(self):
        c, _, _, order = self.context[6]
        results = []
        for domain in hybrid.DOMAINS:
            cfg, _ = self.bounds.domain_config(c, domain, .01)
            _, z = self.modules["core"].original_allocation(.2, np.full(6, .8 / 6), .6, order, cfg["bounds"])
            results.append(self.objective(6, domain).evaluate(z, .8))
        self.assertAlmostEqual(results[0].score, results[1].score, places=12)
        self.assertAlmostEqual(results[0].violation, results[1].violation, places=12)

    def test_bootstrap_resamples_layouts(self):
        rows = []
        for lid, difference in ((1, 1.), (2, 3.)):
            for rep in (7, 17, 27):
                for method, rate in (("gnn_short_pso", 4. + difference), ("random_short_pso", 4.)):
                    rows.append({"job_id": str(lid), "layout_id": lid, "replicate": rep, "variant": "qos_bound",
                        "regime": "unseen_k", "method": method, "gated_bob_rate": rate, "passed": True})
        result = hybrid.bootstrap_contrast(rows, "gnn_short_pso", "random_short_pso", "qos_bound", "unseen_k", 1, 2000)
        self.assertEqual(result["independent_layouts"], 2)
        self.assertEqual(result["mean_gated_rate_difference"], 2.)
        self.assertEqual(result["gated_difference_ci_lower"], 1.)
        self.assertEqual(result["gated_difference_ci_upper"], 3.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--bounds-tools", type=Path)
    parser.add_argument("--covariance-tools", type=Path)
    ARGS, rest = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *rest])
