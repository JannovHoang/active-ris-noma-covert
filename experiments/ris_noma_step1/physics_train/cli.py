"""Fixed-budget training and read-only verification/inference replay."""
import argparse
from pathlib import Path
import sys
import time
import traceback
from filelock import FileLock, Timeout
from .data import ensure_output, preflight, protected_inventory
from .io import checked, digest, frozen, identity, read, save, safe_child

MUTABLE = {"invocation.json", "invocation.json.sha256", "verification.json", "verification.json.sha256",
           "replay.json", "replay.json.sha256", "failure.json", "inventory.json", "inventory.json.sha256"}


def scientific_files(output):
    return {p.relative_to(output).as_posix(): digest(p) for p in sorted(Path(output).rglob("*"))
            if p.is_file() and p.relative_to(output).as_posix() not in MUTABLE}


def verify_inventory(output, signature):
    old = checked(Path(output) / "inventory.json")
    if old["run_manifest_sha256"] != signature or old["files"] != scientific_files(output):
        raise ValueError("A completed training artifact is missing or changed")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Retrain updated-physics GNN and pooled MLP; no final test.")
    action = parser.add_mutually_exclusive_group(required=True)
    for name, help_text in [("plan", "validate fixed dataset and print the budget without training"),
                            ("check", "two genuine short fits, one seed, three epochs, separate output"),
                            ("train", "six fits, three seeds, 200 epochs; resume committed epochs"),
                            ("verify", "verify frozen checkpoints, histories, metrics and receipts"),
                            ("replay", "repeat inference of all best checkpoints on every train/validation input")]:
        action.add_argument("--" + name, action="store_true", help=help_text)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    mode = "check" if args.check else "full"
    try:
        output = ensure_output(repo, args.output or repo / "results/physics_train" / mode)
        if (args.verify or args.replay) and (output / "manifest.json").is_file():
            mode = read(output / "manifest.json")["plan"]["mode"]
        dataset = args.dataset or repo / "datasets/physics_data/full"
        runtime, manifest, data, protected = preflight(repo, dataset, mode)
        if args.plan:
            import json
            print(json.dumps({k: manifest[k] for k in ("schema", "dataset", "parameters", "planned_training_runs",
                  "optimizer_steps_per_epoch", "planned_optimizer_steps")}, indent=2), flush=True)
            print("No optimizer updates, PSO, channel generation, physical checkpoint selection or final-test access.", flush=True)
            return 0
        output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output.parent / (output.name + ".lock")), timeout=0):
            return execute(runtime, manifest, data, protected, output, args)
    except Timeout:
        print("Another process holds this training output lock.", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Keep the output; rerun the same mode to resume from committed epochs.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        if "output" in locals() and output.is_dir():
            from .io import write
            write(output / "failure.json", {"completed": False, "type": type(exc).__name__, "error": str(exc),
                                            "traceback": traceback.format_exc(), "final_test_used": False})
        print("TRAINING FAILED: " + str(exc), file=sys.stderr, flush=True)
        return 1


def execute(runtime, manifest, data, protected, output, args):
    from .fit import train_fit
    from .report import export_predictions, plot_history, save_history_csv, summarize
    started = time.perf_counter()
    signature = manifest["run_manifest_sha256"]
    if not (output / "manifest.json").exists():
        if args.verify or args.replay or (output.exists() and any(output.iterdir())):
            raise ValueError("No matching manifest; use an empty new output folder")
        output.mkdir(parents=True, exist_ok=True)
    frozen(output / "manifest.json", manifest)
    if (output / "inventory.json").exists():
        verify_inventory(output, signature)
    if args.verify or args.replay:
        if not (output / "inventory.json").is_file():
            raise ValueError("Training is not complete")
        summary, models, history = summarize(runtime, manifest, data, output, replay=args.replay)
        if checked(output / "summary.json") != summary or checked(output / "models.json") != models:
            raise ValueError("Frozen training summary/checkpoint pool differs from saved records")
        value = {"run_manifest_sha256": signature, "completed": True,
                 "dataset_sha256": manifest["dataset"]["dataset_sha256"], "new_training_runs": 0,
                 "optimizer_steps": 0, "new_pso_runs": 0, "new_fading_bank_generations": 0,
                 "final_test_used": False, "saved_optimizer_slots_and_snapshots_verified": True,
                 "normalizer_recomputed_from_train_inputs_only": True,
                 "physical_selection_performed": False, "communication_feasibility_evaluated": False}
        if args.replay:
            value.update(inference_checkpoints_replayed=len(summary["by_fit"]),
                         predictions_replayed=len(summary["by_fit"]) * sum(len(v) for v in data["views"].values()),
                         scope="Inference replay on saved train/validation inputs, not a new independent physical test.")
        save(output / ("replay.json" if args.replay else "verification.json"), value)
    else:
        from .tests.test_training import run_checks
        unit = run_checks(runtime, manifest, data)
        steps, trained, reused = 0, 0, 0
        for kind in manifest["plan"]["architectures"]:
            for seed in manifest["plan"]["seeds"]:
                path = output / "fits" / f"{kind}_s{seed}" / "fit.json"
                if path.is_file():
                    from .report import verify_fit
                    fit, _ = verify_fit(runtime, manifest, output, kind, seed)
                    count = 0
                else:
                    fit, count = train_fit(runtime, manifest, data, output, kind, seed)
                export_predictions(runtime, manifest, data, output, fit)
                steps += count; trained += int(count > 0); reused += int(count == 0)
        summary, models, history = summarize(runtime, manifest, data, output)
        frozen(output / "models.json", models)
        frozen(output / "data_checks.json", {"run_manifest_sha256": signature, "completed": True, **data["info"]})
        checks = {"run_manifest_sha256": signature, "completed": True, "unit_checks": unit,
                  "optimizer_budget_verified": summary["optimizer_steps"] == manifest["planned_optimizer_steps"],
                  "checkpoint_selection_uses_validation_regression_only": True,
                  "missing_labels_excluded_from_loss_not_predictions": True,
                  "all_predicted_intervals_simplex_and_rf_checks_passed": True,
                  "normalizer_reused_and_train_only": True, "audit_outcomes_used_for_training": False,
                  "old_neural_weights_loaded": False, "physical_gradient": False,
                  "physical_selection_performed": False, "final_test_used": False,
                  "original_files_verified_unchanged": len(protected)}
        if not checks["optimizer_budget_verified"]:
            raise ValueError("Optimizer budget mismatch")
        frozen(output / "checks.json", checks)
        frozen(output / "summary.json", summary)
        attrs = output / ".gitattributes"
        if attrs.exists() and attrs.read_bytes() != b"* -text\n":
            raise ValueError("Training artifact byte-preservation attributes changed")
        attrs.write_bytes(b"* -text\n")
        save_history_csv(output / "history.csv", history)
        if not (output / "loss_curves.png").exists():
            plot_history(output / "loss_curves.png", history, manifest["plan"]["seeds"])
        if any(output.rglob("*.tmp")):
            raise ValueError("Uncommitted temporary artifact remains; keep the output for inspection")
        frozen(output / "inventory.json", {"run_manifest_sha256": signature, "files": scientific_files(output)})
        value = {"run_manifest_sha256": signature, "completed": True, "mode": manifest["plan"]["mode"],
                 "fits_trained_this_invocation": trained, "fits_reused_from_cache": reused,
                 "optimizer_steps_this_invocation": steps, "seconds": time.perf_counter() - started,
                 "new_pso_runs": 0, "new_fading_bank_generations": 0, "final_test_used": False}
        save(output / "invocation.json", value)
        value = {**value, "summary": summary}
    if protected != protected_inventory(runtime.repo):
        raise ValueError("Protected source, input dataset or historical files changed")
    if (output / "failure.json").exists():
        (output / "failure.json").unlink()
    import json
    print(json.dumps(value, indent=2), flush=True)
    return 0
