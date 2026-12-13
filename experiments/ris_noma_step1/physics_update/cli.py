import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback
from . import SCHEMA
from .radio import read_profile
from .runtime import HERE, Runtime, digest


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify integrated covariance, mb/s bounds, RF audit, GNN/MLP interfaces; no PSO or training.")
    parser.add_argument("--check", action="store_true", help="run the complete step-one verification")
    parser.add_argument("--repo", type=Path, required=True, help="Active-RIS-NOMA repository root")
    parser.add_argument("--output", type=Path, help="new result folder under <repo>/results/physics_update")
    args = parser.parse_args(argv)
    if not args.check:
        parser.error("Pass --check; this entry point does not generate labels or train models")
    repo = args.repo.resolve()
    output = args.output.resolve() if args.output else repo / "results" / "physics_update" / "step1"
    allowed = repo / "results" / "physics_update"
    if not output.is_relative_to(allowed) or output == allowed:
        parser.error("Output must be a subfolder of <repo>/results/physics_update")
    files = sorted(p for p in HERE.rglob("*") if p.is_file() and (p.suffix in (".py", ".json", ".md") or p.name == ".gitignore") and "__pycache__" not in p.parts)
    identity = {str(p.relative_to(HERE)): digest(p, text=True) for p in files}
    code_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if (output / "summary.json").is_file():
        saved = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if saved.get("package_sha256") != code_sha:
            parser.error("Output belongs to another package version; use a new folder under results/physics_update")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary = {"schema": SCHEMA, "step": 1, "completed": False, "package_sha256": code_sha,
               "started_utc": datetime.now(timezone.utc).isoformat(), "new_pso_runs": 0,
               "pso_objective_evaluations": 0, "new_training_runs": 0, "optimizer_steps": 0,
               "new_label_rows": 0, "final_test_used": False, "python": platform.python_version(),
               "platform": platform.platform(), "output": str(output), "scope": "Step-one integration verification on fixed development proposals only."}
    try:
        import numpy as np
        import scipy
        from .checks import core_checks, integration_checks, inventory
        profile = read_profile()
        print("Preflight: authenticating the archived development runtime and selected checkpoints", flush=True)
        runtime = Runtime(repo)
        before = inventory(repo)
        print("Checking covariance identities, exact RF intervals and ID-aware simplex decoder", flush=True)
        unit = core_checks()
        integration = integration_checks(runtime, profile, lambda message: print(message, flush=True))
        after = inventory(repo)
        if before != after:
            changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
            raise AssertionError(f"Protected files changed: {changed[:8]}")
        checks = {"completed": True, "unit_checks": unit, "integration": integration,
                  "authenticated_baseline_files": len(runtime.verified_files), "original_files_verified_unchanged": len(before),
                  "protected_inventory_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
                  "final_test_used": False}
        write_json(output / "checks.json", checks)
        (output / "checks.log").write_text(unit["log"], encoding="utf-8")
        write_json(output / "package_hashes.json", identity)
        write_json(output / "profile.json", profile)
        summary.update(completed=True, unit_tests=unit["tests_run"], saved_development_rows=integration["saved_development_rows"],
                       independent_audits=integration["independent_audits"], diagnostic_objective_calls=integration["diagnostic_objective_calls"],
                       audit_flags_match_saved_rf_results=True, original_files_verified_unchanged=len(before),
                       gnn_parameters=integration["neural"]["models"]["gnn"]["parameters"],
                       mlp_parameters=integration["neural"]["models"]["mlp"]["parameters"],
                       head_bounds_per_scenario=True, full_covariance=True, exact_mean_rf_interval=True,
                       numpy=np.__version__, scipy=scipy.__version__, torch=integration["neural"]["torch_version"],
                       seconds=time.perf_counter() - started)
        write_json(output / "summary.json", summary)
        if (output / "failure.log").is_file():
            (output / "failure.log").unlink()
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    except Exception as exc:
        summary.update(error_type=type(exc).__name__, error=str(exc), seconds=time.perf_counter() - started)
        write_json(output / "summary.json", summary)
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"CHECK FAILED: {exc}\nSee {output / 'failure.log'}", file=sys.stderr, flush=True)
        return 1

