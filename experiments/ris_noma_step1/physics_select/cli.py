"""Resumable development selection and read-only numerical checks."""
import argparse
from pathlib import Path
import sys
import time
import traceback
from filelock import FileLock, Timeout
from .analysis import freeze_models, freeze_protocol, summarize
from .design import ensure_output, preflight
from .engine import freeze_searches, run_phase
from .io import checked, identity, immutable, load, protected_inventory, save, scientific_files, verify_inventory
from .proposals import freeze_proposals


def main(argv=None):
    p = argparse.ArgumentParser(description="Physical development selection of updated GNN/MLP checkpoints; no final test.")
    action = p.add_mutually_exclusive_group(required=True)
    for name in ("plan", "check", "run", "verify", "replay"):
        action.add_argument("--" + name, action="store_true")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--workers", type=int, default=2, choices=(1, 2))
    args = p.parse_args(argv)
    try:
        repo = args.repo.resolve()
        mode = "check" if args.check else "full"
        output = ensure_output(repo, args.output or repo / "results/physics_select" / mode)
        if (args.verify or args.replay) and (output / "manifest.json").exists():
            mode = checked(output / "manifest.json")["plan"]["mode"]
        runtime, manifest, inputs, protected = preflight(repo, mode)
        if args.plan:
            import json
            print(json.dumps({k: manifest[k] for k in ("schema", "counts", "source_commit", "training_manifest_sha256")}, indent=2), flush=True)
            print("No PSO, neural optimizer updates, fading generation or final-test access.", flush=True)
            return 0
        output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(output.parent / (output.name + ".lock")), timeout=0):
            return execute(runtime, manifest, inputs, protected, output, args)
    except Timeout:
        print("Another process holds this output lock.", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Keep output and rerun the same command to reuse completed groups.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        if "output" in locals() and output.is_dir():
            from physics_data.storage import write
            write(output / "failure.json", {"completed": False, "error": str(exc), "traceback": traceback.format_exc(), "final_test_used": False})
        print("SELECTION FAILED: " + str(exc), file=sys.stderr, flush=True)
        return 1


def execute(runtime, manifest, inputs, protected, output, args):
    from .verify import verify_all, replay
    signature = manifest["manifest_sha256"]
    started = time.perf_counter()
    if not (output / "manifest.json").exists():
        if args.verify or args.replay or (output.exists() and any(output.iterdir())):
            raise ValueError("A matching manifest is required; use an empty new output folder")
        output.mkdir(parents=True, exist_ok=True)
    immutable(output / "manifest.json", manifest, signature)
    if (output / "inventory.json").exists():
        verify_inventory(output, signature)
    if args.verify or args.replay:
        if not (output / "inventory.json").is_file():
            raise ValueError("Selection is not complete")
        result = verify_all(runtime, manifest, inputs, output)
        if args.replay:
            result = replay(runtime, manifest, output)
        save(output / ("replay.json" if args.replay else "verification.json"), result)
    elif (output / "inventory.json").exists():
        result = {"manifest_sha256": signature, "completed": True, "all_groups_reused_from_cache": True,
                  "pso_runs_executed_this_invocation": 0, "new_training_runs": 0, "optimizer_steps": 0,
                  "new_fading_bank_generations": 0, "final_test_used": False, "seconds": time.perf_counter() - started}
        save(output / "invocation.json", result)
    else:
        from .tests.test_protocol import run_checks
        from .report import export_tables
        unit = run_checks(runtime, manifest, inputs)
        freeze_proposals(runtime, manifest, inputs, output)
        print("Frozen every checkpoint/delta allocation; starting independent model selection.", flush=True)
        reused_selection = run_phase(runtime, manifest, output, "selection", args.workers)
        choice = freeze_models(manifest, output)
        print("Frozen models/deltas: " + str(choice["choices"]), flush=True)
        reused_searches = run_phase(runtime, manifest, output, "search", args.workers)
        freeze_searches(manifest, output)
        print("Frozen every PSO allocation; starting independent budget selection.", flush=True)
        reused_budget = run_phase(runtime, manifest, output, "budget", args.workers)
        protocol = freeze_protocol(manifest, output)
        print("Frozen short budget: " + str(protocol["budget_selection"]["chosen_short_budget"]) + "; starting independent confirmation.", flush=True)
        reused_audit = run_phase(runtime, manifest, output, "audit", args.workers)
        verified = verify_all(runtime, manifest, inputs, output, complete=False)
        summary = summarize(manifest, output)
        immutable(output / "summary.json", summary, signature)
        checks = {"manifest_sha256": signature, "completed": True, "unit_checks": unit,
                  "all_assessments_verified": verified["assessment_rows_verified"],
                  "all_validation_cases_included": True, "all_candidate_allocations_frozen_before_selection": True,
                  "model_choice_frozen_before_psos": True, "psos_frozen_before_budget_bank": True,
                  "protocol_frozen_before_audit": True, "audit_used_for_selection": False,
                  "same_base_random_swarm_and_motion_keys": summary["same_base_random_swarm_and_motion_keys"],
                  "all_rf_domain_evaluations_valid": True, "original_files_verified_unchanged": len(protected),
                  "new_training_runs": 0, "optimizer_steps": 0, "new_label_rows": 0, "final_test_used": False}
        immutable(output / "checks.json", checks, signature)
        export_tables(manifest, summary, output)
        attrs = output / ".gitattributes"
        if attrs.exists() and attrs.read_bytes() != b"* -text\n":
            raise ValueError("Output byte-preservation attributes changed")
        attrs.write_bytes(b"* -text\n")
        if any(output.rglob("*.tmp")):
            raise ValueError("Uncommitted temporary files remain; keep output for inspection")
        immutable(output / "inventory.json", {"manifest_sha256": signature, "files": scientific_files(output)}, signature)
        per_group = manifest["counts"]["planned_pso_runs"] // len([j for j in manifest["groups"] if j["layout_id"] in manifest["plan"]["calibration_layouts"]])
        result = {"manifest_sha256": signature, "completed": True, "mode": manifest["plan"]["mode"],
                  "pso_runs_executed_this_invocation": manifest["counts"]["planned_pso_runs"] - reused_searches * per_group,
                  "pso_runs_reused_from_cache": reused_searches * per_group, "new_training_runs": 0,
                  "optimizer_steps": 0, "final_test_used": False,
                  "production_fading_banks_generated_this_invocation": manifest["counts"]["planned_production_fading_banks"]
                      - reused_selection - reused_searches - reused_budget - reused_audit,
                  "seconds": time.perf_counter() - started}
        save(output / "invocation.json", result)
        result = {**result, "summary": summary}
    if protected != protected_inventory(runtime.repo):
        raise ValueError("A protected source, dataset, checkpoint or historical result changed")
    if (output / "failure.json").exists():
        (output / "failure.json").unlink()
    import json
    print(json.dumps(result, indent=2), flush=True)
    return 0
