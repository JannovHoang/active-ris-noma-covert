import argparse
from pathlib import Path
import sys
import time
import traceback
from .setup import preflight, protected_inventory, jobs
from .storage import cached, identity, read, save, write


def main(argv=None):
    parser = argparse.ArgumentParser(description="Integrated development pilot with frozen old-model baselines; no new training or final test.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="show the fixed full plan without sampling banks")
    action.add_argument("--check", action="store_true", help="small independent plumbing run: 4 PSO runs, 150 radio objective evaluations")
    action.add_argument("--run", action="store_true", help="run or resume the declared 20-group full development pilot")
    action.add_argument("--verify", action="store_true", help="verify saved pools, flags and tables without generating banks or running PSO")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    mode = "check" if args.check else "full"
    output = args.output.resolve() if args.output else repo / "results" / "physics_pilot" / mode
    allowed = repo / "results" / "physics_pilot"
    if not output.is_relative_to(allowed) or output == allowed:
        parser.error("Output must be a subfolder of <repo>/results/physics_pilot")
    if args.verify and (output / "manifest.json").exists():
        mode = read(output / "manifest.json")["plan"]["mode"]
    started = time.perf_counter()
    try:
        runtime, manifest = preflight(repo, mode)
        from .pipeline import geometry_only, run
        from physics_update.radio import allocation_domain, read_profile
        profile = read_profile()
        for job in jobs(manifest["plan"]):
            c, layout, _ = geometry_only(runtime, job, manifest["plan"]["search_samples"])
            allocation_domain(c, layout, profile).require_nonempty()
        before = protected_inventory(repo)
        manifest["protected_inventory_sha256"] = identity(before)
        manifest["protected_file_count"] = len(before)
        signature = identity(manifest)
        manifest["manifest_sha256"] = signature
        if args.plan:
            import json
            print(json.dumps({"core_source_commit": manifest["core_source_commit"], "mode": mode,
                              "counts": manifest["counts"], "cases": manifest["plan"]["cases"],
                              "public_counts": manifest["plan"]["public_counts"],
                              "pso_settings_inherited": manifest["pso_settings_inherited"]}, indent=2), flush=True)
            return 0
        output.mkdir(parents=True, exist_ok=True)
        previous = cached(output / "manifest.json", signature)
        if previous is None:
            if args.verify:
                raise ValueError("There is no saved pilot manifest to verify")
            if any(output.iterdir()):
                raise ValueError("Output contains files without this manifest; use a fresh output subfolder")
            save(output / "manifest.json", manifest)
        elif previous != manifest:
            raise ValueError("Output has another code/input/environment identity; use a fresh subfolder")
        from .analysis import verify_and_summarize, write_tables
        if args.verify:
            summary, checks = verify_and_summarize(runtime, manifest, output, signature)
            saved_summary = cached(output / "summary.json", signature)
            if saved_summary is None or any(saved_summary.get(k) != v for k, v in summary.items()):
                raise ValueError("Saved summary does not match independent recomputation")
            if before != protected_inventory(repo):
                raise ValueError("Protected files changed during verification")
            value = {"manifest_sha256": signature, "completed": True, "summary_recomputed": True,
                     "candidate_freeze_verified": True, "new_pso_runs_this_invocation": 0,
                     "new_bank_generations_this_invocation": 0, "new_training_runs": 0, "final_test_used": False,
                     "original_files_verified_unchanged": len(before)}
            save(output / "verification.json", value)
            print(value, flush=True)
            return 0
        from .tests.test_protocol import run_checks
        unit = run_checks(runtime)
        result = run(runtime, manifest, output, signature, lambda message: print(message, flush=True))
        summary, checks = verify_and_summarize(runtime, manifest, output, signature)
        after = protected_inventory(repo)
        if before != after:
            raise ValueError("Protected source, weights, historical outputs or inputs changed")
        checks.update(unit_checks=unit, original_files_verified_unchanged=len(before),
                      protected_inventory_sha256=identity(before), no_old_files_changed=True)
        summary.update(pso_runs_executed_this_invocation=result["executed"], pso_runs_reused_from_cache=result["reused"],
                       original_files_verified_unchanged=len(before), seconds_this_invocation=time.perf_counter() - started)
        save(output / "checks.json", {"manifest_sha256": signature, **checks})
        save(output / "summary.json", summary)
        write_tables(output, summary)
        if (output / "failure.json").is_file():
            (output / "failure.json").unlink()
        import json
        print(json.dumps({k: summary[k] for k in ("completed", "mode", "new_pso_runs", "objective_evaluations",
                         "primary_proposals", "diagnostic_proposals", "all_primary_rf_passed", "new_training_runs",
                         "pilot_full_pso_selected", "pilot_selected_audit_passed", "pso_runs_executed_this_invocation",
                         "pso_runs_reused_from_cache", "final_test_used", "by_method")}, indent=2), flush=True)
        return 0
    except Exception as exc:
        if output.is_dir():
            write(output / "failure.json", {"completed": False, "error": str(exc), "type": type(exc).__name__,
                                           "traceback": traceback.format_exc(), "final_test_used": False})
        print(f"PILOT FAILED: {exc}\nKeep the output for inspection: {output}", file=sys.stderr, flush=True)
        return 1
