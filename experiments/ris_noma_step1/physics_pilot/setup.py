"""Authenticate the installed core and freeze a pilot before reading outcomes."""
from copy import deepcopy
import importlib
from pathlib import Path
import platform
import numpy as np
import scipy
import torch
from .storage import HERE, read, file_hash, identity, package_hashes

METHODS = ("full_pso", "random_short_pso", "mlp_direct", "gnn_direct", "mlp_short_pso", "gnn_short_pso")


def load_core(repo):
    root = Path(repo).resolve()
    parent = root / "experiments" / "ris_noma_step1"
    manifest = read(HERE / "core_manifest.json")
    for row in manifest["files"]:
        p = parent / "physics_update" / row["path"]
        if not p.is_file() or file_hash(p, text=True) != row["sha256_text_lf"]:
            raise ValueError(f"Step-one core missing or changed: {p}")
    import sys
    sys.path.insert(0, str(parent))
    core = importlib.import_module("physics_update")
    if Path(core.__file__).resolve().parent != parent / "physics_update":
        raise ValueError("Another physics_update package was imported")
    runtime = importlib.import_module("physics_update.runtime").Runtime(root)
    return runtime, manifest


def make_plan(mode):
    plan = read(HERE / "plan.json")
    if mode == "check":
        plan = deepcopy(plan)
        plan.update(mode="check", cases=[{"layout_id": 8499, "power_dbm": 35., "xi": .8}], public_counts=[2],
                    seed_pairs=[{"model_seed": 7, "pso_seed": 101}], search_samples=512,
                    selection_samples=2048, audit_samples=2048, short_budget=30, full_budget=60,
                    streams={name: value + 900 for name, value in plan["streams"].items()})
    elif mode != "full":
        raise ValueError("mode must be full or check")
    return plan


def jobs(plan):
    return [{"id": f"validation_l{case['layout_id']:06d}_k{k}", "layout_id": case["layout_id"],
             "n_public": k, "split": "validation", "regime": "fresh_integration_development",
             "power_dbm": case["power_dbm"], "xi": case["xi"]}
            for case in plan["cases"] for k in plan["public_counts"]]


def counts(plan):
    groups = len(jobs(plan))
    seeds = len(plan["seed_pairs"])
    return {"bank_groups": groups, "primary_proposals": groups * seeds * 6,
            "diagnostic_proposals": groups * seeds * 2, "proposal_family_per_group": seeds * 8,
            "planned_pso_runs": groups * seeds * 4,
            "planned_objective_evaluations": groups * seeds * (plan["full_budget"] + 3 * plan["short_budget"]),
            "alpha_per_group_and_role": plan["alpha_total"] / (2 * groups)}


def protected_inventory(repo):
    root = Path(repo)
    paths = [root / "experiments", root / "tools"]
    paths += [p for p in (root / "results").iterdir()
              if p.is_dir() and p.name not in ("physics_pilot", "step7h_test40")]
    found = {}
    for folder in paths:
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts:
                found[p.relative_to(root).as_posix()] = file_hash(p)
    return found


def preflight(repo, mode):
    runtime, source = load_core(repo)
    plan = make_plan(mode)
    settings = runtime.plan["pso_settings"]
    if any(plan[name] % settings["swarm_size"] for name in ("short_budget", "full_budget")):
        raise ValueError("Budgets must include complete swarms, including initialization")
    # Doc metadata split de tranh trung layout; khong doc final-test samples/results.
    old = {j["layout_id"] for j in runtime.plan["jobs"]}
    dataset = read(runtime.development / "inputs" / "dataset.json")
    for values in dataset.get("config", {}).get("splits", {}).values():
        old.update(values)
    old.update(runtime.plan.get("test_layout_ids", []))
    old.update(range(8100, 8104)); old.update(range(8200, 8212)); old.update(range(8300, 8308))
    if any(j["layout_id"] in old for j in jobs(plan)):
        raise ValueError("New pilot layouts overlap a declared historical layout set")
    if len(set(plan["streams"].values())) != 5:
        raise ValueError("Bank and PSO streams must be distinct")
    return runtime, {"schema": "integrated_physics_pilot_v1", "plan": plan, "counts": counts(plan),
                     "core_source_commit": source["source_commit"], "core_manifest_sha256": identity(source),
                     "pilot_package_hashes": package_hashes(), "pso_settings_inherited": settings,
                     "environment": {"python": platform.python_version(), "platform": platform.system(),
                                     "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
                     "final_test_used": False, "new_training_runs": 0, "optimizer_steps": 0}
