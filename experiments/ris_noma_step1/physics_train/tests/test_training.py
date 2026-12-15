"""Data isolation, mask behavior, optimizer resume and checkpoint integrity."""
from copy import deepcopy
from pathlib import Path
import io
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from physics_update.models import allocation_loss
from ..data import ensure_output, make_plan, packed, supervised
from ..fit import errors, make_model, train_fit
from ..io import checked, commit_progress, digest, identity, load_progress, tensor_identity

_RUNTIME = _MANIFEST = _DATA = None


def tiny():
    m, d = deepcopy(_MANIFEST), {"normalizer": _DATA["normalizer"], "views": {}}
    for split in ("train", "validation"):
        rows = supervised(_DATA["views"][split])
        d["views"][split] = [r for k in (2, 5) for r in [next(v for v in rows if v["n_public"] == k)]]
    m["plan"].update(epochs=2, snapshot_epochs=[1, 2], batch_size=2)
    m["optimizer_steps_per_epoch"] = 1
    m["run_manifest_sha256"] = identity({k: v for k, v in m.items() if k != "run_manifest_sha256"})
    return m, d


class TrainingChecks(unittest.TestCase):
    def test_fixed_full_and_separate_short_budget(self):
        a, b = make_plan("full"), make_plan("check")
        self.assertEqual((a["epochs"], len(a["seeds"]), len(a["architectures"])), (200, 3, 2))
        self.assertEqual((b["epochs"], b["seeds"]), (3, [7]))
        self.assertFalse(a["physical_gradient"])

    def test_output_cannot_overwrite_dataset_or_historical_results(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            ensure_output(repo, repo / "results/physics_train/full")
            for path in ("datasets/physics_data/full", "results/physics_train", "results/step7h_development32"):
                with self.assertRaises(ValueError):
                    ensure_output(repo, repo / path)

    def test_missing_labels_not_zero_targets_or_audit_filter(self):
        row = deepcopy(supervised(_DATA["views"]["train"])[0])
        row["audit_passed"] = False
        missing = {**row, "label_available": False, "allocation_original_id": None, "selected_id": None}
        self.assertEqual(supervised([row, missing]), [row])
        self.assertIsNone(missing["allocation_original_id"])

    def test_metrics_match_masked_regression_loss(self):
        m, d = tiny()
        tensors = packed(_RUNTIME, d["views"]["train"], d["normalizer"], True)
        target = tensors["target"]
        pred = target + .001
        result = errors(pred, target, tensors["node_mask"])
        self.assertAlmostEqual(result["weighted_loss"], allocation_loss(pred, target, tensors["node_mask"]).item(), places=16)
        self.assertAlmostEqual(result["mse"], .000001, places=15)

    def test_fresh_models_and_parameter_counts(self):
        with patch("physics_update.models.import_archived_weights", side_effect=AssertionError("Old weights forbidden")):
            for kind, expected in (("gnn", 24387), ("mlp", 24291)):
                a = make_model(_RUNTIME, kind, _MANIFEST["plan"], 7)
                b = make_model(_RUNTIME, kind, _MANIFEST["plan"], 17)
                self.assertEqual(sum(v.numel() for v in a.parameters()), expected)
                self.assertNotEqual(tensor_identity(a.state_dict()), tensor_identity(b.state_dict()))

    def test_public_permutation_equivariance(self):
        row = next(r for r in supervised(_DATA["views"]["train"]) if r["n_public"] == 5)
        changed = deepcopy(row)
        graph = changed["graph"]
        permutation = np.r_[0, np.arange(5, 0, -1)]
        inverse = np.argsort(permutation)
        graph["node_raw"] = np.asarray(graph["node_raw"])[permutation].tolist()
        graph["edge_index"] = inverse[np.asarray(graph["edge_index"])].tolist()
        a = packed(_RUNTIME, [row], _DATA["normalizer"])
        b = packed(_RUNTIME, [changed], _DATA["normalizer"])
        for kind in ("gnn", "mlp"):
            model = make_model(_RUNTIME, kind, _MANIFEST["plan"], 7).eval()
            with torch.inference_mode():
                x, y = model(**a).numpy()[0], model(**b).numpy()[0]
            np.testing.assert_allclose(y, np.r_[x[0], x[1:-1][::-1], x[-1]], atol=3e-7, rtol=3e-6)

    def test_padding_does_not_change_real_allocation(self):
        m, d = tiny()
        a = packed(_RUNTIME, d["views"]["train"][:1], d["normalizer"])
        b = packed(_RUNTIME, d["views"]["train"], d["normalizer"])
        for kind in ("gnn", "mlp"):
            model = make_model(_RUNTIME, kind, m["plan"], 7).eval()
            with torch.inference_mode():
                x, y = model(**a)[0].numpy(), model(**b)[0].numpy()
            np.testing.assert_allclose(x, np.r_[y[:3], y[-1]], atol=3e-7, rtol=3e-6)
            self.assertTrue(np.all(y[3:-1] == 0))

    def test_epoch_resume_matches_uninterrupted_weights_and_history(self):
        m, d = tiny()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind in ("gnn", "mlp"):
                first, count = train_fit(_RUNTIME, m, d, root / "straight", kind, 7, log=lambda *a, **k: None)
                with self.assertRaises(InterruptedError):
                    train_fit(_RUNTIME, m, d, root / "resume", kind, 7, stop_after_epoch=1, log=lambda *a, **k: None)
                resumed, remaining = train_fit(_RUNTIME, m, d, root / "resume", kind, 7, log=lambda *a, **k: None)
                self.assertEqual(first["final_state_sha256"], resumed["final_state_sha256"])
                self.assertEqual(first["best_epoch"], resumed["best_epoch"])
                self.assertEqual(first["best_validation_errors"], resumed["best_validation_errors"])
                self.assertEqual(remaining, 1)
                h = Path("fits") / f"{kind}_s7" / "history.json"
                self.assertEqual(checked(root / "straight" / h), checked(root / "resume" / h))

    def test_transaction_ignores_uncommitted_slot_but_rejects_changed_active_slot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            payload = {"run_manifest_sha256": "run", "epoch": 1, "model": {"w": torch.ones(2)}}
            commit_progress(root, payload)
            (root / "state_b.pt").write_bytes(b"interrupted inactive write")
            self.assertEqual(load_progress(root, "run")["epoch"], 1)
            with self.assertRaises(ValueError):
                load_progress(root, "other")
            (root / "state_a.pt").write_bytes(b"changed committed state")
            with self.assertRaises(ValueError):
                load_progress(root, "run")

    def test_validation_changes_do_not_refit_saved_normalizer(self):
        before = deepcopy(_DATA["normalizer"])
        changed = deepcopy(_DATA["views"]["validation"][:1])
        changed[0]["graph"]["node_raw"][0][2] += 1.
        packed(_RUNTIME, changed, _DATA["normalizer"])
        self.assertEqual(_DATA["normalizer"], before)


def run_checks(runtime, manifest, data):
    global _RUNTIME, _MANIFEST, _DATA
    _RUNTIME, _MANIFEST, _DATA = runtime, manifest, data
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TrainingChecks))
    if not result.wasSuccessful():
        raise AssertionError(log.getvalue())
    return {"successful": True, "tests_run": result.testsRun,
            "scope": "Temporary optimizer/model protocol tests; not additional production fits or physical tests."}
