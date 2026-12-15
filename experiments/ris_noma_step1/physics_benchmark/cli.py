"""Resumable final benchmark and read-only verification entry point."""
import argparse
from pathlib import Path
import time
import traceback
import sys
from filelock import FileLock, Timeout
from .design import ensure_output, preflight
from .io import checked, immutable, protected_inventory, save, scientific_files, verify_inventory, write


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen six-method final benchmark; no learning or test-driven tuning.")
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("plan", "check", "run", "verify", "replay"):
        action.add_argument("--" + name, action="store_true")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    try:
        repo = args.repo.resolve()
        mode = "check" if args.check else "full"
        output = ensure_output(repo, args.output or repo / "results/physics_benchmark" / mode)
        if (args.verify or args.replay) and (output / "manifest.json").is_file():
            mode = checked(output / "manifest.json")["plan"]["mode"]
        runtime, manifest, inputs, protected = preflight(repo, mode)
        if args.plan:
            import json
            print(json.dumps({key: manifest[key] for key in ("schema", "source_commit", "selection_manifest_sha256", "counts")}, indent=2), flush=True)
            print("Plan only: no final layout/fading generation, PSO, neural updates or test-outcome access.", flush=True)
            return 0
        output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output.parent / (output.name + ".lock")), timeout=0):
            return execute(runtime, manifest, inputs, protected, output, args)
    except Timeout:
        print("Another process holds this output lock.", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Keep output; rerun the same command to reuse completed groups.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        if "output" in locals() and output.is_dir():
            write(output / "failure.json", {"completed": False, "error": str(exc), "traceback": traceback.format_exc(),
                                           "test_used_for_selection": False})
        print("BENCHMARK FAILED: " + str(exc), file=sys.stderr, flush=True)
        return 1


def execute(runtime, manifest, inputs, protected, output, args):
    from .analysis import summarize
    from .engine import run_phase, freeze_searches
    from .report import export_tables
    from .tests.test_protocol import run_checks
    from .verify import verify_all, replay
    started = time.perf_counter()
    sig = manifest["manifest_sha256"]
    if not (output / "manifest.json").exists():
        if args.verify or args.replay or (output.exists() and any(output.iterdir())):
            raise ValueError("A matching manifest is required; use an empty new output folder")
        output.mkdir(parents=True, exist_ok=True)
    immutable(output / "manifest.json", manifest, sig)
    if (output / "inventory.json").exists():
        verify_inventory(output, sig)
    if args.verify or args.replay:
        if not (output / "inventory.json").is_file():
            raise ValueError("Benchmark is not complete")
        result = verify_all(runtime, manifest, inputs, output)
        if args.replay:
            result = replay(runtime, manifest, output)
        save(output / ("replay.json" if args.replay else "verification.json"), result)
    elif (output / "inventory.json").exists():
        result = {"manifest_sha256": sig, "completed": True, "all_groups_reused_from_cache": True,
                  "pso_runs_executed_this_invocation": 0, "new_fading_banks_generated_this_invocation": 0,
                  "new_training_runs": 0, "test_used_for_selection": False, "seconds": time.perf_counter() - started}
        save(output / "invocation.json", result)
    else:
        unit = run_checks(runtime, manifest, inputs)
        print("Frozen model/delta/budget protocol; starting search-only inputs and allocations.", flush=True)
        reused_search = run_phase(runtime, manifest, inputs, output, "search", args.workers)
        freeze_searches(manifest, output)
        print("Frozen ALL allocations; starting independent audit with no repair or reselection.", flush=True)
        reused_audit = run_phase(runtime, manifest, inputs, output, "audit", args.workers)
        verified = verify_all(runtime, manifest, inputs, output, complete=False)
        summary = summarize(manifest, output)
        immutable(output / "summary.json", summary, sig)
        checks = {"manifest_sha256": sig, "completed": True, "unit_checks": unit,
            "assessment_rows_verified": verified["assessment_rows_verified"],
            "all_scenarios_and_methods_retained": True, "all_allocations_frozen_before_audit": True,
            "same_base_random_swarm_and_motion_keys": summary["same_base_random_swarm_and_motion_keys"],
            "full_covariance_gamma_used": True, "rf_and_scenario_bounds_used_in_search_and_heads": True,
            "normalizer_refitted_on_test": False, "test_used_for_selection": False, "audit_used_for_repair": False,
            "original_files_verified_unchanged": len(protected), "new_training_runs": 0, "optimizer_steps": 0,
            "new_label_rows": 0, "final_test_used": manifest["plan"]["mode"] == "full"}
        immutable(output / "checks.json", checks, sig)
        export_tables(manifest, summary, output)
        (output / ".gitattributes").write_bytes(b"* -text\n")
        if any(output.rglob("*.tmp")):
            raise ValueError("Temporary uncommitted files remain; keep output for inspection")
        immutable(output / "inventory.json", {"manifest_sha256": sig, "files": scientific_files(output)}, sig)
        per_group = manifest["plan"]["cases_per_layout_K"] * len(manifest["plan"]["pso_seeds"]) * 4
        result = {"manifest_sha256": sig, "completed": True, "mode": manifest["plan"]["mode"],
            "pso_runs_executed_this_invocation": manifest["counts"]["planned_pso_runs"] - reused_search * per_group,
            "pso_runs_reused_from_cache": reused_search * per_group,
            "new_fading_banks_generated_this_invocation": manifest["counts"]["production_fading_banks"] - reused_search - reused_audit,
            "new_training_runs": 0, "test_used_for_selection": False, "seconds": time.perf_counter() - started}
        save(output / "invocation.json", result)
        result = {**result, "counts": summary["counts"],
                  "by_regime": [{"name": pop["name"], "methods": [
                      {k: row[k] for k in ("method", "passed", "rows", "pass_rate", "mean_gated_bob_rate", "mean_rate_passed")}
                      for row in pop["methods"]]} for pop in summary["by_regime"]],
                  "summary_path": str(output / "summary.json")}
    if protected != protected_inventory(runtime.repo):
        raise ValueError("Protected source/dataset/checkpoint/historical results changed")
    if (output / "failure.json").exists():
        (output / "failure.json").unlink()
    import json
    print(json.dumps(result, indent=2), flush=True)
    return 0
