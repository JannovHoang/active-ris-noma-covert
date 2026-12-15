"""Replay regression and deterministic RF/domain checks, without channel banks."""
from pathlib import Path
import numpy as np
import torch
from physics_update.models import AllocationNetwork
from physics_update.radio import RadioState, rf_report
from .data import packed
from .fit import errors, subset
from .io import tensor_identity, torch_load


def load_model(runtime, path, manifest):
    checkpoint = torch_load(path)
    if (checkpoint.get("format") != "physics_update_learning_v1" or checkpoint.get("producer") != "physics_train_v1"
            or checkpoint["run_manifest_sha256"] != manifest["run_manifest_sha256"]
            or checkpoint["normalization"] != manifest["normalizer"]
            or checkpoint["dataset_sha256"] != manifest["dataset"]["dataset_sha256"]
            or checkpoint["training_config"] != manifest["plan"]
            or checkpoint["training_layout_ids"] != manifest["training_layout_ids"]
            or checkpoint["physical_gradient"] or checkpoint["physical_selection_performed"]
            or checkpoint["test_used_for_training_or_selection"]):
        raise ValueError("Checkpoint schema, input or training protocol mismatch")
    c = checkpoint["model_config"]
    model = AllocationNetwork(runtime, checkpoint["model_kind"], c["hidden"], c["layers"], c["mlp_inner"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if (tensor_identity(model.state_dict()) != checkpoint["state_sha256"]
            or sum(p.numel() for p in model.parameters()) != checkpoint["parameters"]):
        raise ValueError("Checkpoint weight identity/parameter count mismatch")
    model.eval()
    return model, checkpoint


def predict_rows(runtime, model, rows, manifest):
    data = packed(runtime, rows, manifest["normalizer"])
    values = []
    with torch.inference_mode():
        for start in range(0, len(rows), manifest["plan"]["evaluation_batch_size"]):
            batch, _ = subset(data, slice(start, start + manifest["plan"]["evaluation_batch_size"]))
            values.append(model(**batch).cpu().numpy())
    prediction = np.concatenate(values)
    result, n_labeled, weighted, mse = [], 0, 0., 0.
    checks = {"finite": True, "simplex": True, "intervals": True, "padding_zero": True,
              "alice_rf": True, "ris_rf": True, "gain": True}
    for i, row in enumerate(rows):
        k = row["n_public"]
        raw = prediction[i]
        a = np.r_[raw[:k + 1], raw[-1]]
        g = np.asarray(row["graph"]["global_raw"])
        bounds = np.asarray(row["graph"]["physical_bounds"])
        # Cong suat RF la ham dai so cua input; khong sinh bank/DEP/QoS tai day.
        radio = RadioState(float(10. ** g[2]), float(g[3] ** 2), int(g[4]), float(10. ** g[6]), float(10. ** g[8]))
        power, rf = rf_report(radio, a[-1], manifest["profile"])
        flags = {"finite": bool(np.isfinite(a).all()),
                 "simplex": bool(np.all(a[:-1] >= 0) and abs(a[:-1].sum() - 1.) <= 2e-12),
                 "intervals": bool(bounds[0, 0] - 2e-14 <= a[0] <= bounds[0, 1] + 2e-14
                                   and bounds[1, 0] - 2e-14 <= a[-1] <= bounds[1, 1] + 2e-14),
                 "padding_zero": bool(np.all(raw[k + 1:-1] == 0)), **rf}
        for key, ok in flags.items():
            checks[key] = checks[key] and ok
        metric = None
        if row["label_available"]:
            e2 = (a - np.asarray(row["allocation_original_id"])) ** 2
            metric = {"weighted_loss": float((32 * e2[0] + 2 * e2[1:-1].mean() + e2[-1]) / 35),
                      "mse": float(e2.mean())}
            weighted += metric["weighted_loss"]
            mse += metric["mse"]
            n_labeled += 1
        result.append({"scenario_id": row["scenario_id"], "split": row["split"], "layout_id": row["layout_id"],
                       "n_public": k, "label_available": row["label_available"], "allocation_original_id": a.tolist(),
                       "regression_error": metric, "deterministic_checks": flags,
                       "alice_mean_rf_w": power["alice_mean_rf_w"], "ris_mean_rf_w": power["ris_mean_rf_w"],
                       "rho2": power["rho2"]})
    if not all(checks.values()):
        raise ArithmeticError("A network prediction violates RF, bounds, simplex or padding")
    metrics = {"weighted_loss": weighted / n_labeled, "mse": mse / n_labeled,
               "inputs": len(rows), "labeled": n_labeled, "missing": len(rows) - n_labeled,
               "deterministic_checks": checks, "communication_feasibility_evaluated": False}
    return result, metrics
