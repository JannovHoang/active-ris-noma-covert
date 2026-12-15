"""Frozen checkpoint pool, regression predictions and loss-curve reports."""
from pathlib import Path
import csv
import numpy as np
from .io import checked, digest, frozen, identity, safe_child, tensor_identity, torch_load
from .predict import load_model, predict_rows


def export_predictions(runtime, manifest, data, output, fit):
    path = safe_child(output, fit["candidates"]["best"]["path"])
    model, checkpoint = load_model(runtime, path, manifest)
    metrics = {}
    for split in ("train", "validation"):
        rows, metrics[split] = predict_rows(runtime, model, data["views"][split], manifest)
        frozen(Path(output) / "fits" / f"{fit['kind']}_s{fit['seed']}" / f"predictions_{split}.json",
               {"run_manifest_sha256": manifest["run_manifest_sha256"], "checkpoint_sha256": digest(path),
                "rows": rows, "metrics": metrics[split]})
    np.testing.assert_allclose(metrics["validation"]["weighted_loss"], fit["best_validation_errors"]["weighted_loss"], rtol=3e-13, atol=2e-16)
    return metrics


def verify_fit(runtime, manifest, output, kind, seed):
    from .io import load_progress
    plan, signature = manifest["plan"], manifest["run_manifest_sha256"]
    folder = Path(output) / "fits" / f"{kind}_s{seed}"
    fit = checked(folder / "fit.json")
    history = checked(folder / "history.json")
    state = load_progress(folder, signature)
    expected_steps = plan["epochs"] * manifest["optimizer_steps_per_epoch"]
    if (fit["run_manifest_sha256"] != signature or not fit["completed"] or fit["kind"] != kind or fit["seed"] != seed
            or fit["epochs_completed"] != plan["epochs"] or fit["optimizer_steps"] != expected_steps
            or fit["parameters"] != manifest["parameters"][kind]
            or state["epoch"] != plan["epochs"] or history["rows"] != state["history"]
            or [r["epoch"] for r in history["rows"]] != list(range(plan["epochs"] + 1))):
        raise ValueError("Fit budget, history or resume identity mismatch")
    best = min(history["rows"][1:], key=lambda r: (r["validation"]["weighted_loss"], r["epoch"]))
    if fit["best_epoch"] != best["epoch"] or fit["best_validation_errors"] != best["validation"]:
        raise ValueError("Checkpoint was not selected by predeclared validation regression loss")
    expected_names = {f"epoch_{e:03d}" for e in plan["snapshot_epochs"]} | {"best"}
    if set(fit["candidates"]) != expected_names or tensor_identity(state["model"]) != fit["final_state_sha256"]:
        raise ValueError("Snapshot inventory or final weights differ")
    adam_steps = [int(v["step"].item()) for v in state["optimizer"]["state"].values()]
    if not adam_steps or any(v != expected_steps for v in adam_steps):
        raise ValueError("Adam's committed step counters differ from the declared budget")
    for name, ref in fit["candidates"].items():
        path = safe_child(output, ref["path"])
        model, checkpoint = load_model(runtime, path, manifest)
        expected_epoch = fit["best_epoch"] if name == "best" else int(name.split("_")[1])
        expected_state = state["best_state"] if name == "best" else state["snapshots"][str(expected_epoch)]["state"]
        if (digest(path) != ref["sha256"] or checkpoint["epoch"] != expected_epoch or checkpoint["seed"] != seed
                or checkpoint["model_kind"] != kind or checkpoint["state_sha256"] != tensor_identity(expected_state)
                or checkpoint["validation_errors"] != ref["validation_errors"]
                or checkpoint["validation_errors"] != history["rows"][expected_epoch]["validation"]):
            raise ValueError("Candidate weights or metadata differ from committed epoch state")
    return fit, history["rows"]


def summarize(runtime, manifest, data, output, replay=False):
    fits, pool, metrics = [], {}, []
    history_rows = []
    for kind in manifest["plan"]["architectures"]:
        for seed in manifest["plan"]["seeds"]:
            fit, history = verify_fit(runtime, manifest, output, kind, seed)
            key = f"{kind}_s{seed}"
            fits.append(fit)
            for name, ref in fit["candidates"].items():
                pool[f"{key}_{name}"] = {"kind": kind, "seed": seed, **ref}
            split_metrics = {}
            if replay:
                model, checkpoint = load_model(runtime, safe_child(output, fit["candidates"]["best"]["path"]), manifest)
            for split in ("train", "validation"):
                saved = checked(Path(output) / "fits" / key / f"predictions_{split}.json")
                if saved["checkpoint_sha256"] != fit["candidates"]["best"]["sha256"] or saved["run_manifest_sha256"] != manifest["run_manifest_sha256"]:
                    raise ValueError("Predictions refer to another frozen checkpoint")
                validate_saved_predictions(saved, data["views"][split])
                if replay:
                    rows, metric = predict_rows(runtime, model, data["views"][split], manifest)
                    if [r["scenario_id"] for r in rows] != [r["scenario_id"] for r in saved["rows"]]:
                        raise ValueError("Inference replay scenario IDs differ")
                    for a, b in zip(rows, saved["rows"]):
                        np.testing.assert_allclose(a["allocation_original_id"], b["allocation_original_id"], rtol=2e-12, atol=2e-14)
                        if a["deterministic_checks"] != b["deterministic_checks"]:
                            raise ValueError("Inference replay deterministic flags differ")
                    for field in ("weighted_loss", "mse"):
                        np.testing.assert_allclose(metric[field], saved["metrics"][field], rtol=2e-12, atol=2e-15)
                split_metrics[split] = saved["metrics"]
            metrics.append({"kind": kind, "seed": seed, "best_epoch": fit["best_epoch"],
                            "best_validation_weighted_loss": fit["best_validation_errors"]["weighted_loss"],
                            "best_validation_mse": fit["best_validation_errors"]["mse"],
                            "train": split_metrics["train"], "validation": split_metrics["validation"],
                            "parameters": fit["parameters"], "optimizer_steps": fit["optimizer_steps"]})
            history_rows.extend({"kind": kind, "seed": seed, "epoch": h["epoch"],
                "train_weighted_loss": h["train"]["weighted_loss"], "validation_weighted_loss": h["validation"]["weighted_loss"],
                "train_mse": h["train"]["mse"], "validation_mse": h["validation"]["mse"]} for h in history)
    summary = {"schema": "physics_train_v1", "run_manifest_sha256": manifest["run_manifest_sha256"],
        "completed": True, "mode": manifest["plan"]["mode"], "dataset_sha256": manifest["dataset"]["dataset_sha256"],
        "new_training_runs": len(fits), "optimizer_steps": sum(f["optimizer_steps"] for f in fits),
        "epochs_per_fit": manifest["plan"]["epochs"], "by_fit": metrics,
        "checkpoint_candidates": len(pool), "data_counts": data["info"]["counts"],
        "normalizer_training_graph_count": manifest["normalizer"]["training_graph_count"],
        "old_neural_weights_loaded": False, "physical_gradient": False, "physical_selection_performed": False,
        "communication_feasibility_evaluated": False, "output_delta": 0.,
        "final_test_used": False, "reserved_test_generated": False, "new_pso_runs": 0, "new_fading_bank_generations": 0,
        "scope": manifest["plan"]["scope"]}
    models = {"run_manifest_sha256": manifest["run_manifest_sha256"], "dataset_sha256": summary["dataset_sha256"],
              "candidates": pool, "selection_scope": "Validation regression loss only; physical development selection is not performed."}
    return summary, models, history_rows


def validate_saved_predictions(saved, inputs):
    from physics_update.radio import RadioState, rf_report
    from physics_update.radio import read_profile
    rows = saved["rows"]
    if len(rows) != len(inputs) or [r["scenario_id"] for r in rows] != [r["scenario_id"] for r in inputs]:
        raise ValueError("Prediction inventory differs from the full input split")
    labeled, weighted, mse = 0, 0., 0.
    for pred, source in zip(rows, inputs):
        k, a = source["n_public"], np.asarray(pred["allocation_original_id"], float)
        if (pred["label_available"] != source["label_available"] or pred["n_public"] != k or a.shape != (k + 2,)
                or not np.isfinite(a).all() or not all(pred["deterministic_checks"].values())):
            raise ValueError("Prediction label mask/shape/flags mismatch")
        b = np.asarray(source["graph"]["physical_bounds"])
        if (np.any(a[:-1] < 0) or abs(a[:-1].sum() - 1.) > 2e-12
                or not b[0, 0] - 2e-14 <= a[0] <= b[0, 1] + 2e-14
                or not b[1, 0] - 2e-14 <= a[-1] <= b[1, 1] + 2e-14):
            raise ValueError("Saved prediction violates simplex/bounds")
        g = np.asarray(source["graph"]["global_raw"])
        radio = RadioState(float(10. ** g[2]), float(g[3] ** 2), int(g[4]), float(10. ** g[6]), float(10. ** g[8]))
        power, rf = rf_report(radio, a[-1], read_profile())
        if not all(rf.values()) or any(pred["deterministic_checks"][key] != ok for key, ok in rf.items()):
            raise ValueError("Saved RF checks disagree with recomputed input-based powers")
        for key in ("alice_mean_rf_w", "ris_mean_rf_w", "rho2"):
            np.testing.assert_allclose(pred[key], power[key], rtol=2e-13, atol=2e-14)
        if source["label_available"]:
            e2 = (a - np.asarray(source["allocation_original_id"])) ** 2
            w = float((32 * e2[0] + 2 * e2[1:-1].mean() + e2[-1]) / 35)
            m = float(e2.mean())
            np.testing.assert_allclose([w, m], [pred["regression_error"]["weighted_loss"], pred["regression_error"]["mse"]], rtol=3e-13, atol=2e-16)
            weighted += w; mse += m; labeled += 1
        elif pred["regression_error"] is not None:
            raise ValueError("Missing labels must not enter regression metrics")
    expected = saved["metrics"]
    if (expected["inputs"] != len(inputs) or expected["labeled"] != labeled or expected["missing"] != len(inputs) - labeled
            or expected["communication_feasibility_evaluated"]):
        raise ValueError("Prediction metric counts or scope differ")
    np.testing.assert_allclose([weighted / labeled, mse / labeled], [expected["weighted_loss"], expected["mse"]], rtol=3e-13, atol=2e-16)


def save_history_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def plot_history(path, rows, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(seeds), 2, figsize=(10, 3.2 * len(seeds)), squeeze=False)
    for i, seed in enumerate(seeds):
        for j, kind in enumerate(("gnn", "mlp")):
            r = [x for x in rows if x["seed"] == seed and x["kind"] == kind]
            ax = axes[i, j]
            ax.plot([x["epoch"] for x in r], [x["train_weighted_loss"] for x in r], label="Train")
            ax.plot([x["epoch"] for x in r], [x["validation_weighted_loss"] for x in r], label="Validation")
            ax.set(title=f"{kind.upper()} / seed {seed}", xlabel="Epoch", ylabel="Weighted regression loss")
            ax.set_yscale("log"); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
