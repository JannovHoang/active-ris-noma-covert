"""Authenticate frozen learning exports without using fading audit outcomes."""
from copy import deepcopy
from pathlib import Path
import importlib
import math
import platform
import sys
import numpy as np
import scipy
import torch
from .io import HERE, checked, digest, identity, package_hashes, read

SCHEMA = "physics_train_v1"


def load_runtime(repo):
    repo = Path(repo).resolve()
    source = read(HERE / "source_manifest.json")
    for row in source["files"]:
        p = repo / row["path"]
        if not p.is_file() or digest(p, True) != row["sha256_text_lf"]:
            raise ValueError(f"Pinned dependency missing or changed: {p}")
    sys.path.insert(0, str(repo / "experiments/ris_noma_step1"))
    return importlib.import_module("physics_data.design").load_runtime(repo)[0], source


def make_plan(mode):
    plan = read(HERE / "plan.json")
    if mode == "check":
        plan.update(mode="check", seeds=[7], epochs=3, snapshot_epochs=[1, 3])
    elif mode != "full":
        raise ValueError("Unknown training mode")
    if (plan["device"] != "cpu" or plan["threads"] != 1 or plan["physical_gradient"]
            or plan["physical_selection_performed"] or plan["output_delta"] != 0
            or plan["adam_decoupled_weight_decay"]):
        raise ValueError("This stage is fixed CPU supervised regression with coupled Adam")
    if plan["epochs"] < 1 or plan["epochs"] not in plan["snapshot_epochs"]:
        raise ValueError("The final epoch must be a declared snapshot")
    if (plan["architectures"] != ["gnn", "mlp"] or len(set(plan["seeds"])) != len(plan["seeds"])
            or sorted(set(plan["snapshot_epochs"])) != plan["snapshot_epochs"]
            or min(plan["snapshot_epochs"]) < 1 or max(plan["snapshot_epochs"]) > plan["epochs"]):
        raise ValueError("Invalid fixed architecture/seed/snapshot plan")
    return plan


def ensure_output(repo, output):
    allowed = Path(repo).resolve() / "results/physics_train"
    out = Path(output).resolve()
    if not out.is_relative_to(allowed) or out == allowed:
        raise ValueError("Output must be a subfolder of <repo>/results/physics_train")
    return out


def supervised(rows):
    # Chi bo target null khoi loss; khong doc audit_passed de loc nhan.
    return [r for r in rows if r["label_available"]]


def load_dataset(runtime, dataset, expected_id):
    from physics_update.graph import SCHEMA as graph_schema, validate_graph, fit_normalizer
    from physics_update.allocations import physical_vector
    root = Path(dataset).resolve()
    if not root.is_relative_to(runtime.repo / "datasets/physics_data"):
        raise ValueError("Input must be a physics_data dataset in this repository")
    manifest, index = checked(root / "manifest.json"), checked(root / "dataset.json")
    signature = manifest["manifest_sha256"]
    if (identity({k: v for k, v in manifest.items() if k != "manifest_sha256"}) != signature
            or index["manifest_sha256"] != signature or index["dataset_sha256"] != expected_id
            or identity(index["files"]) != expected_id or manifest["plan"]["mode"] != "full"):
        raise ValueError("Input dataset identity or production mode mismatch")
    for name, value in index["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or digest(p) != value:
            raise ValueError("Learning-export checksum mismatch")
    if manifest["plan"]["public_counts"] != [2, 3, 4, 5] or manifest["reserved_test_generated"]:
        raise ValueError("Only the fixed K=2..5 training dataset is supported")
    for name in ("checks.json", "verification.json", "replay.json"):
        value = checked(root / name)
        if not value["completed"] or value["manifest_sha256"] != signature:
            raise ValueError("Step-3 integrity/verification/replay is not complete")
    learning = checked(root / "learning_index.json")
    normalizer = checked(root / "normalizer.json")
    feature = checked(root / "feature_schema.json")
    if (normalizer["fit_split"] != "train" or feature["graph_schema"] != graph_schema
            or feature["features_from"] != "search bank only" or learning["audit_used_for_label_filter"]):
        raise ValueError("Wrong normalization, feature source or label-selection policy")
    views = {}
    allowed_fields = {"scenario_id", "split", "layout_id", "n_public", "power_dbm", "xi", "graph",
                      "label_available", "allocation_original_id", "selected_id"}
    for split in ("train", "validation"):
        saved = checked(root / f"graphs/{split}.json")
        if saved["split"] != split or saved["manifest_sha256"] != signature:
            raise ValueError("Graph split identity mismatch")
        rows = saved["records"]
        if len({r["scenario_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicated scenario ID")
        for row in rows:
            k = row["n_public"]
            if set(row) != allowed_fields or row["split"] != split or validate_graph(runtime, row["graph"]) != k:
                raise ValueError("Unexpected feature/target fields, split or graph schema")
            if row["label_available"]:
                a = physical_vector(row["allocation_original_id"], k)
                bounds = np.asarray(row["graph"]["physical_bounds"])
                if not (row["selected_id"] and bounds[0, 0] - 1e-13 <= a[0] <= bounds[0, 1] + 1e-13
                        and bounds[1, 0] - 1e-13 <= a[-1] <= bounds[1, 1] + 1e-13):
                    raise ValueError("Selected label violates its declared intervals")
            elif row["allocation_original_id"] is not None or row["selected_id"] is not None:
                raise ValueError("A missing target must remain null")
        selected = [r["scenario_id"] for r in supervised(rows)]
        missing = [r["scenario_id"] for r in rows if not r["label_available"]]
        if learning["splits"][split] != {"scenario_ids": selected, "missing_label_ids": missing}:
            raise ValueError("Regression membership differs from the frozen label choice")
        if not selected:
            raise ValueError("Empty supervised split")
        views[split] = rows
    train_ids = {r["layout_id"] for r in views["train"]}
    val_ids = {r["layout_id"] for r in views["validation"]}
    final = manifest["plan"]["reserved_final"]
    reserved = set(range(final["first_layout"], final["first_layout"] + final["layouts"]))
    if train_ids & val_ids or (train_ids | val_ids) & reserved:
        raise ValueError("Layout splits overlap")
    expected_normalizer = fit_normalizer(runtime, [r["graph"] for r in views["train"]], split="train")
    expected_normalizer.update(source_scenario_ids_sha256=identity([r["scenario_id"] for r in views["train"]]),
                               includes_train_inputs_without_selected_labels=True)
    if normalizer != {"manifest_sha256": signature, **expected_normalizer}:
        raise ValueError("Train-only normalizer differs from its frozen inputs")
    info = {"dataset_sha256": expected_id, "dataset_manifest_sha256": signature,
            "dataset_path": root.relative_to(runtime.repo).as_posix(), "counts": {},
            "normalizer_sha256": index["files"]["normalizer.json"], "train_validation_layouts_disjoint": True,
            "reserved_layouts_unused": True, "audit_outcomes_used_for_training": False,
            "missing_labels_replaced_by_zero": False, "normalizer_refitted_on_validation_or_test": False}
    for split, rows in views.items():
        labeled = supervised(rows)
        info["counts"][split] = {"inputs": len(rows), "labeled": len(labeled), "missing": len(rows) - len(labeled),
                                 "layouts": len({r["layout_id"] for r in rows}),
                                 "layouts_with_labels": len({r["layout_id"] for r in labeled}),
                                 "by_K": {str(k): sum(r["n_public"] == k for r in labeled) for k in [2, 3, 4, 5]}}
    return {"root": root, "manifest": manifest, "normalizer": normalizer, "feature_schema": feature,
            "views": views, "info": info}


def protected_inventory(repo):
    repo = Path(repo)
    roots = [repo / n for n in ("experiments", "tools", "models", "datasets/physics_data")]
    roots += [p for p in (repo / "results").iterdir() if p.is_dir() and p.name not in ("physics_train", "step7h_test40")]
    return {p.relative_to(repo).as_posix(): digest(p) for folder in roots if folder.exists()
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts}


def preflight(repo, dataset, mode):
    runtime, source = load_runtime(repo)
    plan = make_plan(mode)
    data = load_dataset(runtime, dataset, plan["dataset_sha256"])
    from physics_update.models import AllocationNetwork
    params = {kind: sum(p.numel() for p in AllocationNetwork(runtime, kind, plan["hidden"], plan["layers"], plan["mlp_inner"]).parameters())
              for kind in plan["architectures"]}
    if params != {"gnn": 24387, "mlp": 24291}:
        raise ValueError("Architecture parameter counts changed")
    batches = math.ceil(data["info"]["counts"]["train"]["labeled"] / plan["batch_size"])
    fits = len(plan["architectures"]) * len(plan["seeds"])
    protected = protected_inventory(runtime.repo)
    manifest = {"schema": SCHEMA, "plan": plan, "source_commit": source["source_commit"],
                "source_manifest_sha256": identity(source), "package_hashes": package_hashes(),
                "dataset": data["info"], "parameters": params, "profile": data["manifest"]["profile"],
                "normalizer": data["normalizer"], "planned_training_runs": fits,
                "training_layout_ids": sorted({r["layout_id"] for r in data["views"]["train"]}),
                "validation_layout_ids": sorted({r["layout_id"] for r in data["views"]["validation"]}),
                "optimizer_steps_per_epoch": batches, "planned_optimizer_steps": fits * plan["epochs"] * batches,
                "protected_inventory_sha256": identity(protected), "protected_file_count": len(protected),
                "environment": {"python": platform.python_version(), "platform": platform.system(),
                                "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
                "old_neural_weights_loaded": False, "physical_gradient": False, "final_test_used": False,
                "new_pso_runs": 0, "new_fading_bank_generations": 0}
    manifest["run_manifest_sha256"] = identity(manifest)
    return runtime, manifest, data, protected


def packed(runtime, rows, normalizer, targets=False):
    from physics_update.graph import pack_graphs
    from physics_update.models import tensor_batch
    return tensor_batch(pack_graphs(runtime, [r["graph"] for r in rows], normalizer,
                                   [r["allocation_original_id"] for r in rows] if targets else None))
