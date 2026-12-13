from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import numpy as np
from physics_update.radio import Interval, Domain
from physics_pilot.proposals import projected, run_pso, rng, entropy
from physics_pilot.pipeline import verify_freeze
from physics_pilot.setup import make_plan
from physics_pilot.storage import save, cached, read, write, identity


class ProtocolChecks(unittest.TestCase):
    runtime = None

    def test_projection_preserves_simplex_and_public_ratios(self):
        domain = Domain(Interval(.05, .3), Interval(.05, .15), {})
        calibrated, new = projected([.4, .1, .2, .3, .8], domain, .005, .05)
        np.testing.assert_allclose(calibrated[:-1].sum(), 1., atol=1e-15)
        np.testing.assert_allclose(new, [.3, .7 / 6, .7 / 3, .35, .15], atol=2e-15)
        np.testing.assert_allclose(new[1:-1] / new[1], [1, 2, 3], atol=1e-14)
        self.assertAlmostEqual(new[:-1].sum(), 1.)

    def test_nonbinding_projection_is_exact_identity(self):
        domain = Domain(Interval(.05, .49), Interval(.05, .95), {})
        original = np.asarray([.2, .3, .5, .4])
        calibrated, new = projected(original, domain, 0., .05)
        np.testing.assert_array_equal(calibrated, original)
        np.testing.assert_array_equal(new, original)

    def test_receipts_detect_corruption_and_wrong_manifest(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "result.json"
            value = {"manifest_sha256": "correct", "rows": [1, 2]}
            save(path, value)
            self.assertEqual(cached(path, "correct"), value)
            self.assertNotIn(b"\r", path.read_bytes())
            with self.assertRaises(ValueError):
                cached(path, "another")
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                cached(path, "correct")

    def test_freeze_detects_repaired_allocation_even_with_new_receipt(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            proposals = [{"id": "fixed", "allocation": [.2, .3, .5, .1]}]
            frozen = identity(proposals)
            save(output / "proposals.json", {"manifest_sha256": "m", "proposals_sha256": frozen, "proposals": proposals})
            verify_freeze(output, "m", frozen)
            proposals[0]["allocation"][-1] = .2
            save(output / "proposals.json", {"manifest_sha256": "m", "proposals_sha256": frozen, "proposals": proposals})
            with self.assertRaises(ValueError):
                verify_freeze(output, "m", frozen)

    def test_passive_adapter_matches_original_pso_with_random_velocity(self):
        runtime = self.runtime
        module = runtime.module("pso")
        domain = Domain(Interval(.05, .4), Interval(.05, .3), {})

        class Objective:
            k, order = 2, np.array([1, 0])

            def __init__(self):
                self.domain = domain

            def evaluate(self, z, xi):
                return module.Outcome(-float(np.sum((z - .37) ** 2)), 0., True,
                                      {"rf_checks": {"ok": True}, "domain_checks": {"ok": True}, "dep_min": .9})

        objective = Objective()
        plan = make_plan("check")
        c = {"root_seed": 7}
        job = {"layout_id": 8499, "n_public": 2}
        for warm in (None, [.2, .3, .5, .15]):
            y, observed = run_pso(runtime, objective, .8, 60, plan, c, job, 101, warm)
            settings = deepcopy(runtime.plan["pso_settings"])
            settings["sweeps"] = 2
            config = module.PSOSettings(**settings)
            starts = rng(entropy(c, job, plan, "initial", 101)).uniform(size=(config.swarm_size, 3))
            if warm is not None:
                from physics_update.allocations import encode
                starts[0] = encode(warm, objective.order, domain)
            direct = module.optimize(lambda z: objective.evaluate(z, .8), 3, config,
                                     rng(entropy(c, job, plan, "pso", 101)), initial_positions=starts)
            np.testing.assert_array_equal(observed["position"], direct.position)
            self.assertEqual(observed["history"], direct.history)
            self.assertEqual(observed["objective_evaluations"], direct.evaluations)


def run_checks(runtime):
    import io
    ProtocolChecks.runtime = runtime
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolChecks))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"successful": True, "tests_run": result.testsRun, "log": stream.getvalue(),
            "numeric_adapter_checks_are_not_radio_pilot_runs": True}
