"""Authenticate the completed training run and predeclare every selection."""
from copy import deepcopy
from pathlib import Path
import platform
import numpy as np
import scipy
import torch
from physics_train.data import load_runtime as training_runtime, load_dataset
from physics_train.cli import verify_inventory as verify_training_inventory
from physics_train.report import summarize as training_summary
from .io import HERE, checked, identity, package_hashes, protected_inventory, read, file_hash


def make_plan(mode):
    p = read(HERE / "plan.json")
    if mode == "check":
        p.update(mode="check", model_seeds=[7], checkpoint_names=["epoch_020", "best"], deltas=[0., .005],
                 selection_samples=4096, search_samples=512, budget_samples=4096, audit_samples=4096,
                 calibration_layouts=[21000], pso_seeds=[101], short_budgets=[30, 60], full_budget=60)
        p["streams"] = {k: v + 900 for k, v in p["streams"].items()}
        p["replay_group_ids"] = ["validation_l021000_k2", "validation_l021000_k5"]
    elif mode != "full":
        raise ValueError("Mode must be full or check")
    if (p["architectures"] != ["gnn", "mlp"] or p["deltas"][0] != 0
            or sorted(set(p["deltas"])) != p["deltas"] or not 0 <= max(p["deltas"]) < .05
            or len(set(p["streams"].values())) != 6 or not 0 < sum(p["alpha_roles"].values()) <= .05
            or sorted(set(p["short_budgets"])) != p["short_budgets"]
            or any(b < 30 or b % 30 for b in p["short_budgets"] + [p["full_budget"]])):
        raise ValueError("Invalid candidate, random-stream, confidence or PSO plan")
    return p


def group_id(row):
    return f"validation_l{row['layout_id']:06d}_k{row['n_public']}"


def group_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault(group_id(row), []).append(row)
    return {k: sorted(v, key=lambda r: r["scenario_id"]) for k, v in sorted(groups.items())}


def groups(manifest, calibration=False):
    return [x for x in manifest["groups"] if not calibration or x["layout_id"] in manifest["plan"]["calibration_layouts"]]


def role_family(manifest, role):
    p = manifest["plan"]
    cases = manifest["cases_per_group"]
    if role == "selection":
        return cases * manifest["counts"]["model_variants"]
    if role == "budget":
        return cases * len(p["pso_seeds"]) * (1 + 3 * len(p["short_budgets"]))
    if role == "audit":
        return cases * (2 + 4 * len(p["pso_seeds"]))
    raise ValueError("No confidence family for the search bank")


def role_alpha(manifest, role):
    return manifest["plan"]["alpha_roles"][role] / len(groups(manifest, role == "budget"))


def ensure_output(repo, output):
    allowed = Path(repo).resolve() / "results/physics_select"
    out = Path(output).resolve()
    if out == allowed or not out.is_relative_to(allowed):
        raise ValueError("Output must be a subfolder of <repo>/results/physics_select")
    return out


def preflight(repo, mode):
    root = Path(repo).resolve()
    source = read(HERE / "source_manifest.json")
    for row in source["files"]:
        path = root / row["path"]
        if not path.is_file() or file_hash(path, True) != row["sha256_text_lf"]:
            raise ValueError(f"Pinned dependency missing or changed: {path}")
    runtime, _ = training_runtime(root)
    p = make_plan(mode)
    training = root / p["training_path"]
    tm = checked(training / "manifest.json")
    if tm["run_manifest_sha256"] != p["training_run_sha256"] or tm["plan"]["mode"] != "full":
        raise ValueError("Expected the reviewed full Windows training run")
    verify_training_inventory(training, tm["run_manifest_sha256"])
    for name in ("checks.json", "verification.json", "replay.json"):
        value = checked(training / name)
        if value["run_manifest_sha256"] != tm["run_manifest_sha256"] or not value["completed"]:
            raise ValueError("Step-4 verification or replay is incomplete")
    data = load_dataset(runtime, root / p["dataset_path"], p["dataset_sha256"])
    # Khong replay inference Windows voi tolerance bit-strict tren he dieu hanh khac.
    summary, pool, _ = training_summary(runtime, tm, data, training, replay=False)
    if summary != checked(training / "summary.json") or pool != checked(training / "models.json"):
        raise ValueError("Completed training checkpoint pool differs from frozen records")
    rows = deepcopy(data["views"]["validation"])
    if mode == "check":
        rows = [r for r in rows if r["layout_id"] == 21000 and r["n_public"] in (2, 5)
                and int(r["scenario_id"].rsplit("c", 1)[1]) < 2]
    by_group = group_rows(rows)
    sizes = {len(v) for v in by_group.values()}
    if len(sizes) != 1 or not rows or any(r["split"] != "validation" for r in rows):
        raise ValueError("Invalid validation group inventory")
    if mode == "full" and (len(rows) != 512 or len(by_group) != 64):
        raise ValueError("Full selection must include every validation input, including missing labels")
    candidates = {k: v for k, v in pool["candidates"].items()
                  if v["seed"] in p["model_seeds"] and any(k.endswith("_" + n) for n in p["checkpoint_names"])}
    checkpoints = len(p["architectures"]) * len(p["model_seeds"]) * len(p["checkpoint_names"])
    if len(candidates) != checkpoints:
        raise ValueError("Checkpoint inventory differs from the predeclared pool")
    gj = [{"id": key, "split": "validation", "layout_id": rs[0]["layout_id"],
           "n_public": rs[0]["n_public"], "regime": "fresh_updated_physics_labels"}
          for key, rs in by_group.items()]
    calibration = [r for r in rows if r["layout_id"] in p["calibration_layouts"]]
    ncal = len(calibration)
    variants = checkpoints * len(p["deltas"])
    runs = ncal * len(p["pso_seeds"]) * (1 + 3 * len(p["short_budgets"]))
    calls = ncal * len(p["pso_seeds"]) * (p["full_budget"] + 3 * sum(p["short_budgets"]))
    protected = protected_inventory(root)
    manifest = {"schema": "physics_select_v1", "plan": p, "source_commit": source["source_commit"],
        "source_manifest_sha256": identity(source), "package_hashes": package_hashes(),
        "training_manifest_sha256": tm["run_manifest_sha256"], "training_inventory_sha256": file_hash(training / "inventory.json"),
        "dataset_sha256": p["dataset_sha256"], "profile": tm["profile"], "normalizer": tm["normalizer"],
        "groups": gj, "cases_per_group": sizes.pop(), "candidate_checkpoints": candidates,
        "validation_inputs_sha256": identity(rows),
        "counts": {"validation_layouts": len({r["layout_id"] for r in rows}), "validation_groups": len(gj),
            "validation_scenarios": len(rows), "validation_missing_labels": sum(not r["label_available"] for r in rows),
            "checkpoint_entries": checkpoints, "model_variants": variants, "model_assessments": len(rows) * variants,
            "calibration_scenarios": ncal, "planned_pso_runs": runs, "planned_objective_evaluations": calls,
            "budget_assessments": runs, "audit_assessments": 2 * len(rows) + 4 * ncal * len(p["pso_seeds"]),
            "planned_production_fading_banks": 2 * len(gj) + 2 * len({group_id(r) for r in calibration})},
        "protected_file_count": len(protected), "protected_inventory_sha256": identity(protected),
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
        "new_training_runs": 0, "optimizer_steps": 0, "new_label_rows": 0,
        "final_test_used": False, "reserved_test_generated": False}
    manifest["manifest_sha256"] = identity(manifest)
    return runtime, manifest, {"rows": rows, "by_group": by_group, "training": training,
                               "training_manifest": tm, "data": data}, protected
