"""Numerical and integrity checks for the paired covariance PSO pilot."""
import argparse
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import compare_pso as pilot

DEVELOPMENT = None


class PilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helper = pilot.load_helper()
        values = pilot.preflight(cls.helper, DEVELOPMENT, pilot.HERE / "pso_plan.json", "quick")
        cls.dev, runtime, cls.archive, _, lookup, selected, _, _, _ = values
        cls.before = cls.helper.inventory(cls.dev)
        cls.modules = pilot.load_modules(cls.helper, runtime)
        job = lookup[selected[0]["job_id"]]
        # Bank nho chi de test cong thuc; khong thay bank cua thi nghiem chinh.
        cls.c, cls.layout, cls.bank, _ = pilot.generate_bank(cls.dev, cls.archive, cls.modules, job, 256, [7, 4000, 2, 71991])
        cls.order = cls.modules["channels"].public_order(cls.bank)

    @classmethod
    def tearDownClass(cls):
        if cls.before != cls.helper.inventory(cls.dev):
            raise AssertionError("Tests modified the archived development experiment")

    def objective(self, variant, config=None):
        return pilot.make_objective(self.modules, config or self.c, self.layout, self.bank, self.order, .01, variant)

    def test_full_and_quick_counts(self):
        full = pilot.preflight(self.helper, self.dev, pilot.HERE / "pso_plan.json", "full")[-1]
        quick = pilot.preflight(self.helper, self.dev, pilot.HERE / "pso_plan.json", "quick")[-1]
        self.assertEqual((full["planned_pso_runs"], full["planned_objective_evaluations"]), (192, 187200))
        self.assertEqual((quick["planned_pso_runs"], quick["planned_objective_evaluations"]), (8, 1200))
        self.assertNotEqual(full["fresh_audit_stream"], quick["fresh_audit_stream"])

    def test_zero_covariance_preserves_exact_objective(self):
        base, cov = self.objective("baseline"), self.objective("with_covariance")
        cov.xy_covariance = 0.0
        rng = np.random.default_rng(912)
        for _ in range(12):
            z = rng.uniform(size=base.k + 1)
            self.assertEqual(base.evaluate(z, .85), cov.evaluate(z, .85))

    def test_full_variance_matches_direct_paired_samples(self):
        x = np.abs(self.bank.h_tilde[:, -1]) ** 2
        y = np.abs(self.bank.g_scalar_tilde[:, -1]) ** 2
        for ddof in (0, 1):
            c = deepcopy(self.c)
            c["moment_ddof"] = ddof
            objective = self.objective("with_covariance", c)
            captured = []
            namespace = self.modules["cov_evaluate"].__globals__
            original = namespace["fit_gamma"]

            def observe(mean, variance):
                captured.append((mean, variance))
                return original(mean, variance)

            # Quan sat moment ma evaluator THUC SU truyen vao fit_gamma.
            namespace["fit_gamma"] = observe
            z = np.array([.48, .37, .72])
            try:
                objective.evaluate(z, .85)
            finally:
                namespace["fit_gamma"] = original
            mb, _, split = self.modules["core"].decode_allocation(z, objective.k, c["bounds"])
            power = self.modules["metrics"].power_budget(c, self.layout.loss_ar, split)
            a1 = (1 + c["kappa"] ** 2) * power["pa_w"] / (self.layout.loss_ar * self.layout.loss_ru[-1])
            b = float(self.modules["metrics"].dbm_to_w(c["noise_dbm"]["ris"])) / self.layout.loss_ru[-1]
            for (mean, variance), a in zip(captured, ((1 - mb) * a1, a1)):
                direct = power["rho2"] * (a * x + b * y)
                np.testing.assert_allclose([mean, variance], [direct.mean(), direct.var(ddof=ddof)], rtol=2e-13)

    def test_zero_covariance_preserves_entire_pso_trajectory(self):
        base, cov = self.objective("baseline"), self.objective("with_covariance")
        cov.xy_covariance = 0.0
        settings = pilot.settings_for(self.archive, 150, self.modules["pso"])
        a, ta, ha, _ = pilot.run_one(self.modules, base, .85, settings, [7, 4000, 2, 10703, 101, 5])
        b, tb, hb, _ = pilot.run_one(self.modules, cov, .85, settings, [7, 4000, 2, 10703, 101, 5])
        self.assertEqual(ha, hb)
        self.assertEqual(ta, tb)
        np.testing.assert_array_equal(a.position, b.position)
        self.assertEqual(a.evaluations, 150)
        self.assertEqual(a.outcome, b.outcome)

    def test_frozen_record_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            spec = {"job_id": "example"}
            path = out / "search/example.json"
            pilot.commit(self.helper, path, {"allocation": [.2, .8]})
            anchor = pilot.freeze_search(self.helper, out, [spec], "manifest")
            pilot.verify_freeze(out, anchor)
            path.write_text('{"allocation":[0.3,0.7]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                pilot.verify_freeze(out, anchor)
            with self.assertRaises(ValueError):
                pilot.committed(self.helper, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    DEVELOPMENT = args.development
    unittest.main(argv=[__file__, *remaining])
