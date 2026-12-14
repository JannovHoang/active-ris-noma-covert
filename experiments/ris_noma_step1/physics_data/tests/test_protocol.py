from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from ..cli import ensure_output
from ..design import cases, counts, jobs, make_plan, validate_plan
from ..engine import choose_case, search_digest
from ..export import learning_record, normalized_training_inputs
from ..storage import cached, identity, save

_RUNTIME = None


def graph(k=2, offset=0.):
    from physics_update.graph import SCHEMA, profile_signature
    from physics_update.radio import read_profile
    n = k + 1
    ranks = np.r_[n, np.arange(1, n)]
    nodes = np.full((n, 15), offset)
    nodes[:, 0] = np.arange(n) == 0
    nodes[:, 1] = np.arange(n) != 0
    nodes[:, 9] = ranks / n
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    attr = [[float(i != 0 and ranks[i] < ranks[j]), float(i == 0 or ranks[i] > ranks[j])] for i, j in pairs]
    globals_ = np.zeros(24)
    globals_[11:15], globals_[15] = [.05, .49, .05, .95], k
    return {"schema": SCHEMA, "n_public": k, "node_raw": nodes.tolist(), "global_raw": globals_.tolist(),
            "edge_index": np.asarray(pairs).T.tolist(), "edge_attr": attr,
            "physical_bounds": [[.05, .49], [.05, .95]], "physics_profile_sha256": profile_signature(read_profile())}


class ProtocolChecks(unittest.TestCase):
    def test_full_counts_splits_and_no_K6_training(self):
        plan = make_plan("full")
        c = counts(plan)
        self.assertEqual((c["scenarios"], c["planned_pso_runs"], c["planned_objective_evaluations"]), (2560, 7680, 13824000))
        self.assertEqual((c["maximum_train_labels"], c["maximum_validation_labels"]), (2048, 512))
        wrong = deepcopy(plan)
        wrong["splits"]["validation"]["first_layout"] = wrong["splits"]["train"]["first_layout"]
        with self.assertRaises(ValueError):
            validate_plan(wrong)
        wrong = deepcopy(plan)
        wrong["public_counts"] = [2, 6]
        with self.assertRaises(ValueError):
            validate_plan(wrong)

    def test_latin_hypercube_is_reproducible_and_covers_both_axes(self):
        plan = make_plan("full")
        a, b = cases(plan, 7, 20000), cases(plan, 7, 20001)
        self.assertEqual(a, cases(plan, 7, 20000))
        self.assertNotEqual(a, b)
        for field, limits in [("power_dbm", plan["power_dbm_range"]), ("xi", plan["dep_range"])]:
            indices = sorted(int((r[field] - limits[0]) / (limits[1] - limits[0]) * 8) for r in a)
            self.assertEqual(indices, list(range(8)))

    def test_selection_uses_search_and_selection_only_and_ties_by_seed(self):
        row = {"proposals": [{"id": "a", "seed": 202, "search_feasible": True},
                             {"id": "b", "seed": 101, "search_feasible": True},
                             {"id": "c", "seed": 303, "search_feasible": False}]}
        selection = [{"id": "a", "passed": True, "bob_rate": 4.}, {"id": "b", "passed": True, "bob_rate": 4.},
                     {"id": "c", "passed": True, "bob_rate": 10.}]
        self.assertEqual(choose_case(row, selection), "b")
        self.assertIsNone(choose_case(row, [{**r, "passed": False} for r in selection]))

    def test_audit_failure_cannot_remove_a_selected_learning_label(self):
        job = {"split": "train", "layout_id": 20000, "n_public": 2}
        case = {"scenario_id": "case", "power_dbm": 35., "xi": .8, "graph": graph(),
                "proposals": [{"id": "winner", "allocation_original_id": [.2, .5, .3, .4]}]}
        before = learning_record(job, case, "winner")
        case["audit_passed"] = False
        self.assertEqual(before, learning_record(job, case, "winner"))
        self.assertTrue(before["label_available"])
        self.assertNotIn("audit_passed", before)
        self.assertIsNone(learning_record(job, case, None)["allocation_original_id"])

    def test_validation_values_cannot_change_train_normalizer(self):
        views = {"train": [{"scenario_id": "train1", "graph": graph(offset=1.)},
                           {"scenario_id": "train2", "graph": graph(k=5, offset=3.)}],
                 "validation": [{"scenario_id": "val", "graph": graph(offset=100.)}]}
        before = normalized_training_inputs(_RUNTIME, views)
        views["validation"][0]["graph"] = graph(offset=-100000.)
        self.assertEqual(before, normalized_training_inputs(_RUNTIME, views))
        from physics_update.graph import fit_normalizer
        with self.assertRaises(ValueError):
            fit_normalizer(_RUNTIME, [graph()], split="validation")

    def test_receipts_reject_changed_content_and_wrong_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "test.json"
            save(p, {"manifest_sha256": "x", "value": 1})
            self.assertNotIn(b"\r", p.read_bytes())
            self.assertEqual(cached(p, "x")["value"], 1)
            with self.assertRaises(ValueError):
                cached(p, "y")
            p.write_bytes(p.read_bytes().replace(b'"value": 1', b'"value": 2'))
            with self.assertRaises(ValueError):
                cached(p, "x")

    def test_frozen_digest_binds_allocation_and_features(self):
        group = {"job": {"id": "job"}, "order": [0, 1], "cases": [{"scenario_id": "c", "case_index": 0,
                 "power_dbm": 35., "xi": .8, "graph_sha256": "graph1", "domain": {}, "proposals": [
                 {"id": "p", "seed": 101, "allocation_original_id": [.2, .4, .4, .5], "search_feasible": True}]}]}
        first = identity(search_digest(group))
        group["cases"][0]["proposals"][0]["allocation_original_id"][0] = .3
        self.assertNotEqual(first, identity(search_digest(group)))
        group["cases"][0]["graph_sha256"] = "graph2"
        self.assertNotEqual(first, identity(search_digest(group)))

    def test_outputs_cannot_overwrite_legacy_or_reserved_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            ensure_output(repo, repo / "datasets/physics_data/full")
            for bad in [repo / "results/step7h_development32", repo / "datasets/physics_data", repo / "datasets/step7g_learning_curve"]:
                with self.assertRaises(ValueError):
                    ensure_output(repo, bad)

    def test_passive_adapter_preserves_original_pso_and_random_velocity(self):
        from physics_update.radio import Domain, Interval
        from ..physics import pso, entropy
        module = _RUNTIME.module("pso")
        plan = make_plan("check")
        job = jobs(plan)[0]
        case = cases(plan, 7, job["layout_id"])[0]

        class SyntheticObjective:
            k, order = 2, [0, 1]
            domain = Domain(Interval(.05, .49), Interval(.05, .95), {})

            def evaluate(self, z, xi):
                return module.Outcome(float(1 - np.square(z - .37).sum()), 0., True,
                                      {"rf_checks": {"rf": True}, "domain_checks": {"domain": True}, "dep_min": .99})

        actual = pso(_RUNTIME, SyntheticObjective(), case, job, plan, 101)
        settings = dict(_RUNTIME.plan["pso_settings"])
        settings["sweeps"] = plan["pso_budget"] // settings["swarm_size"]
        self.assertGreater(settings["initial_velocity_scale"], 0)
        initial = np.random.default_rng(np.random.SeedSequence(entropy(_RUNTIME, job, plan, "initial", 101, case["case_index"]))).uniform(size=(settings["swarm_size"], 3))
        expected = module.optimize(lambda z: SyntheticObjective().evaluate(z, case["xi"]), 3, module.PSOSettings(**settings),
                                   np.random.default_rng(np.random.SeedSequence(entropy(_RUNTIME, job, plan, "pso", 101, case["case_index"]))),
                                   initial_positions=initial)
        np.testing.assert_array_equal(actual["normalized_position"], expected.position)
        self.assertEqual(actual["history"], expected.history)

    def test_dynamic_heads_accept_exported_masks_and_float64_targets(self):
        import torch
        from physics_update.graph import fit_normalizer, pack_graphs
        from physics_update.models import AllocationNetwork, tensor_batch, allocation_loss
        graphs = [graph(2, 1.), graph(5, 3.)]
        normalizer = fit_normalizer(_RUNTIME, graphs, split="train")
        labels = [[.2, .4, .4, .5], [.2, .16, .16, .16, .16, .16, .5]]
        batch = tensor_batch(pack_graphs(_RUNTIME, graphs, normalizer, labels))
        for kind in ("gnn", "mlp"):
            model = AllocationNetwork(_RUNTIME, kind)
            with torch.inference_mode():
                prediction = model(**{k: v for k, v in batch.items() if k != "target"})
                self.assertTrue(torch.isfinite(allocation_loss(prediction, batch["target"], batch["node_mask"])))
            self.assertEqual(prediction.dtype, torch.float64)
            np.testing.assert_allclose(prediction[:, :-1].sum(-1).numpy(), [1., 1.], atol=2e-15)
            self.assertTrue(bool((prediction[0, 3:-1] == 0).all()))


def run_checks(runtime):
    global _RUNTIME
    _RUNTIME = runtime
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolChecks))
    if not result.wasSuccessful():
        raise AssertionError(log.getvalue())
    return {"successful": True, "tests_run": result.testsRun, "log": log.getvalue(),
            "synthetic_protocol_checks_are_not_radio_pso_runs": True}
