"""CLI for fixed-plan labels, independent verification and audit replay."""
import argparse
from pathlib import Path
import sys
import time
import traceback
from filelock import FileLock, Timeout
from .design import preflight, protected_inventory
from .storage import cached, identity, immutable, read, save, table, write


def ensure_output(repo, output):
    allowed = Path(repo).resolve() / "datasets" / "physics_data"
    output = Path(output).resolve()
    if not output.is_relative_to(allowed) or output == allowed:
        raise ValueError("Output must be a subfolder of <repo>/datasets/physics_data")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Updated-physics PSO train/validation labels; no neural training or final test.")
    action = parser.add_mutually_exclusive_group(required=True)
    for flag, help_text in [("plan", "preview the full fixed plan without creating banks"),
                            ("check", "small separate end-to-end dataset, 16 PSO runs"),
                            ("run", "generate or resume the full 64/16-layout dataset"),
                            ("verify", "recompute saved flags, exports, normalizer and tables without new PSO/banks"),
                            ("replay", "regenerate two fixed audit banks and compare saved physical assessments")]:
        action.add_argument("--" + flag, action="store_true", help=help_text)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=[1, 2], default=None)
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    mode = "check" if args.check else "full"
    try:
        output = ensure_output(repo, args.output or repo / "datasets" / "physics_data" / mode)
        if (args.verify or args.replay) and (output / "manifest.json").exists():
            mode = read(output / "manifest.json")["plan"]["mode"]
        runtime, manifest, protected = preflight(repo, mode)
        if args.plan:
            import json
            print(json.dumps({k: manifest[k] for k in ("source_commit", "counts", "profile")}, indent=2), flush=True)
            print("No bank generation, PSO, neural training or final-test access.", flush=True)
            return 0
        workers = args.workers or (1 if mode == "check" else 2)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Lock nam NGOAI output; khong chen file lock vao bo du lieu cong khai.
        with FileLock(str(output.parent / (output.name + ".lock")), timeout=0):
            return execute(runtime, manifest, protected, output, workers, args)
    except Timeout:
        print("Another process holds this output lock; keep it running or choose another output.", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Keep the output and rerun the same action to resume completed groups.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        if "output" in locals() and output.is_dir():
            write(output / "failure.json", {"completed": False, "type": type(exc).__name__, "error": str(exc),
                                            "traceback": traceback.format_exc(), "final_test_used": False})
        print(f"DATASET FAILED: {exc}", file=sys.stderr, flush=True)
        return 1


def execute(runtime, manifest, protected, output, workers, args):
    started = time.perf_counter()
    signature = manifest["manifest_sha256"]
    output.mkdir(parents=True, exist_ok=True)
    previous = cached(output / "manifest.json", signature)
    if previous is None:
        if args.verify or args.replay:
            raise ValueError("No dataset manifest to verify/replay")
        if any(output.iterdir()):
            raise ValueError("Output is not empty and has no matching manifest; use a fresh folder")
        save(output / "manifest.json", manifest)
    elif previous != manifest:
        raise ValueError("Code/input/dependency identity changed; use a fresh output folder")
    from .verify import verify_records
    from .export import export_dataset, verify_exports
    if args.verify or args.replay:
        summary, checks, views, ledger = verify_records(runtime, manifest, output)
        dataset_sha = verify_exports(runtime, manifest, output, views, ledger)
        saved = cached(output / "summary.json", signature)
        if saved is None or any(saved.get(k) != v for k, v in summary.items()):
            raise ValueError("Saved summary differs from recomputed records")
        if args.replay:
            from .replay import replay
            value = replay(runtime, manifest, output)
        else:
            value = {"manifest_sha256": signature, "completed": True, "summary_recomputed": True,
                     "dataset_sha256": dataset_sha, "feature_label_and_selection_freezes_verified": True,
                     "normalizer_recomputed_from_train_only": True, "audit_failures_retained": True,
                     "new_pso_runs": 0, "new_bank_generations": 0, "new_training_runs": 0,
                     "final_test_used": False, "reserved_test_generated": False}
            save(output / "verification.json", value)
    else:
        from .tests.test_protocol import run_checks
        unit = run_checks(runtime)
        from .engine import run
        result = run(runtime, manifest, output, workers, lambda x: print(x, flush=True))
        summary, checks, views, ledger = verify_records(runtime, manifest, output)
        dataset = export_dataset(runtime, manifest, output, views, ledger)
        verify_exports(runtime, manifest, output, views, ledger)
        checks.update(unit_checks=unit, dataset_exports_verified=True,
                      dataset_sha256=dataset["dataset_sha256"], original_files_verified_unchanged=len(protected))
        summary.update(pso_runs_executed_this_invocation=result["pso_runs_executed_this_invocation"],
                       pso_runs_reused_from_cache=result["pso_runs_reused_from_cache"],
                       workers_this_invocation=workers, seconds_this_invocation=time.perf_counter() - started,
                       dataset_sha256=dataset["dataset_sha256"], original_files_verified_unchanged=len(protected))
        save(output / "checks.json", checks)
        save(output / "summary.json", summary)
        fields = ["split", "n_public", "scenarios", "selected_labels", "missing_labels", "audit_passed",
                  "audit_failed_retained_labels", "selection_label_fraction", "audit_pass_fraction_over_selected",
                  "audit_pass_fraction_over_all_scenarios", "mean_gated_bob_rate_over_all_scenarios", "mean_bob_rate_on_audit_passed"]
        table(output / "coverage.csv", summary["by_split_k"], fields)
        value = {k: summary[k] for k in ("completed", "mode", "new_pso_runs", "objective_evaluations",
                                        "new_training_runs", "final_test_used", "coverage", "by_split")}
    if protected != protected_inventory(runtime.repo):
        raise ValueError("Protected code/weights/historical results changed")
    if (output / "failure.json").is_file():
        (output / "failure.json").unlink()
    import json
    print(json.dumps(value, indent=2), flush=True)
    return 0
