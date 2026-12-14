"""Authenticate dependencies and fix split, scenario and RNG identities."""
from copy import deepcopy
import importlib
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
import torch
from .storage import HERE, file_hash, identity, package_hashes, read


def load_runtime(repo):
    root = Path(repo).resolve()
    parent = root / "experiments" / "ris_noma_step1"
    source = read(HERE / "source_manifest.json")
    for row in source["files"]:
        path = root / row["path"]
        if not path.is_file() or file_hash(path, True) != row["sha256_text_lf"]:
            raise ValueError(f"Authenticated core/pilot source changed or missing: {path}")
    sys.path.insert(0, str(parent))
    module = importlib.import_module("physics_update.runtime")
    if Path(module.__file__).resolve().parent != parent / "physics_update":
        raise ValueError("Imported another physics_update package")
    torch.set_num_threads(1)
    return module.Runtime(root), source


def make_plan(mode):
    plan = read(HERE / "plan.json")
    if mode == "check":
        plan = deepcopy(plan)
        plan.update(mode="check", splits={"train": {"first_layout": 23000, "layouts": 1},
                    "validation": {"first_layout": 23001, "layouts": 1}}, public_counts=[2, 5],
                    cases_per_layout_K=2, pso_seeds=[101, 202], pso_budget=600,
                    search_samples=2048, selection_samples=50000, audit_samples=50000,
                    streams={k: v + 900 for k, v in plan["streams"].items()})
    elif mode != "full":
        raise ValueError("Unknown dataset mode")
    validate_plan(plan)
    return plan


def layout_ids(spec):
    return list(range(spec["first_layout"], spec["first_layout"] + spec["layouts"]))


def validate_plan(plan):
    if set(plan["splits"]) != {"train", "validation"}:
        raise ValueError("Only train/validation can be generated in this step")
    sets = [set(layout_ids(v)) for v in plan["splits"].values()] + [set(layout_ids(plan["reserved_final"]))]
    if any(not x for x in sets) or any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
        raise ValueError("Layout splits overlap or are empty")
    if plan["reserved_final"]["generated"] or any(k not in [2, 3, 4, 5] for k in plan["public_counts"]):
        raise ValueError("Final-test/K6 generation is forbidden in this label step")
    if len(set(plan["public_counts"])) != len(plan["public_counts"]) or len(set(plan["pso_seeds"])) != len(plan["pso_seeds"]):
        raise ValueError("Duplicate K or PSO seed")
    if len(set(plan["streams"].values())) != 6 or plan["cases_per_layout_K"] < 1:
        raise ValueError("Invalid random streams or scenario count")
    if not 0 < plan["alpha_total"] < 1 or not 0 < plan["dep_range"][0] < plan["dep_range"][1] < .97:
        raise ValueError("Invalid confidence/DEP range")


def cases(plan, root_seed, layout_id):
    # Khong dua K vao key nay: cung layout nhan cung cap P/DEP khi doi K.
    fields = [int(root_seed), int(layout_id), plan["streams"]["parameters"], plan["parameter_seed"]]
    rng = np.random.default_rng(np.random.SeedSequence(fields))
    n = plan["cases_per_layout_K"]
    power = (np.arange(n) + rng.uniform(size=n)) / n
    xi = (rng.permutation(n) + rng.uniform(size=n)) / n
    plo, phi = plan["power_dbm_range"]
    xlo, xhi = plan["dep_range"]
    return [{"case_index": i, "power_dbm": float(plo + (phi - plo) * power[i]),
             "xi": float(xlo + (xhi - xlo) * xi[i])} for i in range(n)]


def jobs(plan):
    return [{"id": f"{split}_l{lid:06d}_k{k}", "split": split, "layout_id": lid,
             "n_public": k, "regime": "fresh_updated_physics_labels"}
            for split, spec in plan["splits"].items() for lid in layout_ids(spec) for k in plan["public_counts"]]


def counts(plan):
    groups = len(jobs(plan))
    n, seeds = plan["cases_per_layout_K"], len(plan["pso_seeds"])
    return {"train_layouts": plan["splits"]["train"]["layouts"],
            "validation_layouts": plan["splits"]["validation"]["layouts"], "bank_groups": groups,
            "scenarios": groups * n, "maximum_train_labels": plan["splits"]["train"]["layouts"] * len(plan["public_counts"]) * n,
            "maximum_validation_labels": plan["splits"]["validation"]["layouts"] * len(plan["public_counts"]) * n,
            "planned_pso_runs": groups * n * seeds,
            "planned_objective_evaluations": groups * n * seeds * plan["pso_budget"],
            "selection_family_size": n * seeds, "audit_family_size": n,
            "alpha_per_group_and_role": plan["alpha_total"] / (2 * groups),
            "reserved_test_layouts": plan["reserved_final"]["layouts"]}


def geometry(runtime, job, samples):
    old = runtime.development
    return runtime.module("continuous_data").geometry_from(
        read(old / "inputs/stage_plan.json")["geometry_spec"], read(old / "inputs/physics.json"),
        read(old / "inputs/dataset.json"), job, samples)


def root_seed(runtime):
    return int(read(runtime.development / "inputs/physics.json")["base_config"]["root_seed"])


def protected_inventory(repo):
    root = Path(repo)
    folders = [root / "experiments", root / "tools"]
    folders += [p for p in (root / "results").iterdir() if p.is_dir() and p.name != "step7h_test40"]
    return {p.relative_to(root).as_posix(): file_hash(p) for folder in folders if folder.exists()
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts}


def preflight(repo, mode):
    runtime, source = load_runtime(repo)
    plan = make_plan(mode)
    old = read(runtime.development / "inputs/stage_plan.json")["config"]
    forbidden = set()
    for key in ("training_layout_ids", "validation_layout_ids", "reserved_test_layout_ids"):
        forbidden.update(old.get(key, []))
    prior = read(runtime.development / "inputs/dataset.json")["config"]
    for values in prior["splits"].values():
        forbidden.update(values)
    forbidden.update(range(8100, 8404))
    proposed = set().union(*(set(layout_ids(v)) for v in plan["splits"].values()), set(layout_ids(plan["reserved_final"])))
    if forbidden & proposed:
        raise ValueError("Dataset IDs overlap declared historical layouts")
    settings = runtime.plan["pso_settings"]
    if plan["pso_budget"] % settings["swarm_size"]:
        raise ValueError("PSO budget must include whole swarms")
    from physics_update.radio import allocation_domain, read_profile
    profile = read_profile()
    for job in jobs(plan):
        c, layout, _ = geometry(runtime, job, plan["search_samples"])
        for power in plan["power_dbm_range"]:
            c["total_dbm"] = power
            allocation_domain(c, layout, profile).require_nonempty()
    inv = protected_inventory(repo)
    manifest = {"schema": plan["schema"], "plan": plan, "counts": counts(plan),
                "source_commit": source["source_commit"], "source_manifest_sha256": identity(source),
                "package_hashes": package_hashes(), "profile": profile,
                "pso_settings_inherited": settings, "protected_inventory_sha256": identity(inv),
                "protected_file_count": len(inv), "environment": {"python": platform.python_version(),
                "platform": platform.system(), "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
                "new_training_runs": 0, "optimizer_steps": 0, "old_neural_weights_loaded": False,
                "final_test_used": False, "reserved_test_generated": False}
    signature = identity(manifest)
    manifest["manifest_sha256"] = signature
    return runtime, manifest, inv
