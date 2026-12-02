"""Check analytical caps, domain decoding, PSO controls and frozen records."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import numpy as np
import compare_bounds as bounds

DEVELOPMENT = None
COVARIANCE_TOOLS = None


class BoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot, cls.helper = bounds.load_pilot(COVARIANCE_TOOLS)
        values = bounds.preflight(cls.pilot, cls.helper, DEVELOPMENT, bounds.HERE / "bounds_plan.json", "full")
        cls.dev, _, cls.archive, cls.plan, cls.modules, cls.specs, _, _, cls.info = values
        cls.before = cls.helper.inventory(cls.dev)
        cls.context = {}
        jobs = bounds.declared_jobs(cls.plan)
        # Bank 256 mau chi phuc vu unit test; pilot van dung 10k/100k mau.
        for k in (2, 5, 6):
            spec = next(s for s in cls.specs if s["n_public"] == k)
            c, layout, bank, _ = cls.pilot.generate_bank(cls.dev, cls.archive, cls.modules,
                jobs[spec["job_id"]], 256, [7, spec["layout_id"], k, 71881])
            c = dict(c, total_dbm=spec["power_dbm"])
            order = cls.modules["channels"].public_order(bank)
            cls.context[k] = (c, layout, bank, order)

    @classmethod
    def tearDownClass(cls):
        if cls.before != cls.helper.inventory(cls.dev):
            raise AssertionError("Tests changed an archived development file")

    def test_declared_design_and_independent_streams(self):
        self.assertEqual((self.info["planned_pso_runs"], self.info["planned_objective_evaluations"]), (360, 351000))
        quick = bounds.preflight(self.pilot, self.helper, self.dev, bounds.HERE / "bounds_plan.json", "quick")[-1]
        self.assertEqual((quick["planned_pso_runs"], quick["planned_objective_evaluations"]), (15, 2250))
        self.assertNotEqual(quick["fresh_audit_stream"], self.info["fresh_audit_stream"])
        self.assertEqual(self.plan["layout_ids"], [8100, 8101, 8102, 8103])

    def test_known_caps_and_search_margin(self):
        c = self.context[5][0]
        self.assertAlmostEqual(bounds.bob_cap(c)["theoretical_upper"], .495)
        self.assertEqual(bounds.bob_cap(c)["upper"], .49)
        self.assertAlmostEqual(bounds.bob_cap(c, .01)["upper"], .477797846107047)
        c = self.context[6][0]
        self.assertAlmostEqual(bounds.bob_cap(c)["upper"], .4296280344645426)
        self.assertAlmostEqual(bounds.bob_cap(c, .01)["upper"], .4117193993113265)

    def test_heterogeneous_qos_uses_sum(self):
        c = deepcopy(self.context[2][0])
        c["requirements"]["qos_public"] = [.4, .8]
        expected = (1 + c["kappa"] ** 2) * 2 ** (-1.2) - c["kappa"] ** 2
        self.assertAlmostEqual(bounds.bob_cap(c)["upper"], expected)

    def test_invalid_or_empty_interval_is_rejected(self):
        c = deepcopy(self.context[6][0])
        c["requirements"]["qos_public"] = [1.] * 6
        with self.assertRaises(ValueError):
            bounds.bob_cap(c)
        for invalid in (-.01, np.nan):
            with self.assertRaises(ValueError):
                bounds.bob_cap(self.context[2][0], invalid)

    def test_mapping_preserves_simplex_and_original_config(self):
        rng = np.random.default_rng(418)
        for k, (c, _, _, _) in self.context.items():
            before = deepcopy(c)
            for domain in bounds.DOMAINS:
                cfg, cap = bounds.domain_config(c, domain, .01)
                for z in rng.uniform(size=(12, k + 1)):
                    mb, public, s = self.modules["core"].decode_allocation(z, k, cfg["bounds"])
                    self.assertGreaterEqual(mb, .05)
                    self.assertLessEqual(mb, cap["mb_upper"])
                    self.assertTrue(np.all(public >= 0))
                    self.assertAlmostEqual(mb + public.sum(), 1.)
                    self.assertTrue(.05 <= s <= .95)
            self.assertEqual(c, before)

    def test_same_physical_candidate_has_same_objective(self):
        c, layout, bank, order = self.context[6]
        physical = np.r_[.3, np.full(6, .7 / 6), .6]
        outcomes = []
        for domain in bounds.DOMAINS:
            cfg, _ = bounds.domain_config(c, domain, .01)
            _, z = self.modules["core"].original_allocation(physical[0], physical[1:-1][order],
                physical[-1], order, cfg["bounds"])
            objective = self.pilot.make_objective(self.modules, cfg, layout, bank, order, .01, "with_covariance")
            outcomes.append(objective.evaluate(z, .8))
        for outcome in outcomes[1:]:
            self.assertAlmostEqual(outcome.score, outcomes[0].score, places=12)
            self.assertAlmostEqual(outcome.violation, outcomes[0].violation, places=12)
            self.assertEqual(outcome.feasible, outcomes[0].feasible)

    def test_nonbinding_control_matches_entire_trajectory(self):
        c, layout, bank, order = self.context[2]
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        observed = []
        for domain in bounds.DOMAINS:
            cfg, caps = bounds.domain_config(c, domain, .01)
            obj = bounds.LoggedObjective(self.pilot.make_objective(self.modules, cfg, layout, bank, order,
                .01, "with_covariance"), caps, settings.swarm_size)
            result, trace, trajectory, _ = self.pilot.run_one(self.modules, obj, .8, settings, [7, 8100, 2, 71883])
            observed.append((result, trace, trajectory, obj))
        for result, trace, trajectory, obj in observed[1:]:
            np.testing.assert_array_equal(result.position, observed[0][0].position)
            self.assertEqual(trace, observed[0][1])
            self.assertEqual(trajectory, observed[0][2])
            self.assertEqual(obj.initial_allocations, observed[0][3].initial_allocations)
            self.assertEqual(obj.calls, 150)

    def test_binding_changes_mapping_but_not_normalized_initialization(self):
        c, layout, bank, order = self.context[6]
        settings = self.pilot.settings_for(self.archive, 150, self.modules["pso"])
        hashes = []
        for domain in bounds.DOMAINS:
            cfg, caps = bounds.domain_config(c, domain, .01)
            obj = bounds.LoggedObjective(self.pilot.make_objective(self.modules, cfg, layout, bank, order,
                .01, "with_covariance"), caps, settings.swarm_size)
            _, trace, _, _ = self.pilot.run_one(self.modules, obj, .8, settings, [7, 8100, 6, 71883])
            hashes.append((trace[0]["positions_sha256"], self.pilot.array_digest(obj.initial_allocations)))
        self.assertEqual(len({h[0] for h in hashes}), 1)
        self.assertEqual(len({h[1] for h in hashes}), 3)

    def test_above_qos_cap_cannot_satisfy_public_rates(self):
        c, layout, bank, order = self.context[6]
        cap = bounds.bob_cap(c)["upper"]
        obj = self.pilot.make_objective(self.modules, c, layout, bank, order, 0., "with_covariance")
        rng = np.random.default_rng(19)
        for _ in range(20):
            z = rng.uniform(size=7)
            z[0] = ((cap + .49) / 2 - .05) / .44
            outcome = obj.evaluate(z, .8)
            self.assertFalse(np.all(np.asarray(outcome.metrics["public_mean_rate_bit_s_hz"]) >= .2))

    def test_freeze_detects_modified_search(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            path = output / "search/example.json"
            self.pilot.commit(self.helper, path, {"allocation": [.2, .8]})
            anchor = self.pilot.freeze_search(self.helper, output, [{"job_id": "example"}], "manifest")
            self.pilot.verify_freeze(output, anchor)
            path.write_text('{"allocation":[0.3,0.7]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                self.pilot.verify_freeze(output, anchor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--covariance-tools", type=Path)
    args, rest = parser.parse_known_args()
    DEVELOPMENT, COVARIANCE_TOOLS = args.development, args.covariance_tools
    unittest.main(argv=[sys.argv[0], *rest])
