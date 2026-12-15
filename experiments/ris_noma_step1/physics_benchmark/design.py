"""Authenticate step 5 and predeclare untouched final or diagnostic scenarios."""
from pathlib import Path
import platform
import numpy as np
import scipy
import torch
from physics_train.data import load_runtime, load_dataset
from physics_train.cli import verify_inventory as verify_training_inventory
from physics_select.io import verify_inventory as verify_selection_inventory
from physics_select.analysis import require_protocol
from physics_data.design import root_seed
from .io import HERE, checked, read, identity, file_hash, package_hashes, protected_inventory


def make_plan(mode):
    p = read(HERE / "plan.json")
    if mode == "check":
        p.update(mode="check", public_counts=[2, 6], cases_per_layout_K=2, pso_seeds=[101],
                 search_samples=512, audit_samples=4096, full_budget=60, short_budget=30,
                 bootstrap_repetitions=1000)
        p["streams"] = {k: v + 900 for k, v in p["streams"].items()}
    elif mode != "full":
        raise ValueError("Mode must be full or check")
    if (p["methods"] != ["full_pso", "random_short_pso", "gnn_direct", "mlp_direct", "gnn_short_pso", "mlp_short_pso"]
            or len(set(p["streams"].values())) != 6 or not 0 < p["alpha_total"] <= .05
            or any(b < 30 or b % 30 for b in (p["short_budget"], p["full_budget"]))
            or p["bootstrap_repetitions"] < 1000 or p["bootstrap_confidence"] != .95):
        raise ValueError("Invalid fixed benchmark plan")
    return p


def jobs(plan):
    full = plan["mode"] == "full"
    spec = plan["test_layouts"]
    ids = range(spec["first_layout"], spec["first_layout"] + spec["layouts"]) if full else plan["diagnostic_layouts"]
    split = "test" if full else "diagnostic"
    return [{"id": f"{split}_l{lid:06d}_k{k}", "split": split, "layout_id": lid, "n_public": k,
             "regime": "unseen_k" if k in plan["unseen_public_counts"] else "seen_k"}
            for lid in ids for k in plan["public_counts"]]


def counts(plan):
    groups = len(jobs(plan))
    scenarios = groups * plan["cases_per_layout_K"]
    seeds = len(plan["pso_seeds"])
    return {"layouts": len({j["layout_id"] for j in jobs(plan)}), "bank_groups": groups,
            "scenarios": scenarios, "direct_predictions": 2 * scenarios,
            "planned_pso_runs": 4 * seeds * scenarios,
            "planned_objective_evaluations": scenarios * seeds * (plan["full_budget"] + 3 * plan["short_budget"]),
            "audit_assessments": scenarios * (2 + 4 * seeds), "production_fading_banks": 2 * groups,
            "audit_family_size": plan["cases_per_layout_K"] * (2 + 4 * seeds),
            "alpha_per_group": plan["alpha_total"] / groups}


def ensure_output(repo, output):
    allowed = Path(repo).resolve() / "results/physics_benchmark"
    p = Path(output).resolve()
    if p == allowed or not p.is_relative_to(allowed):
        raise ValueError("Output must be under <repo>/results/physics_benchmark/<mode>")
    return p


def validate_final_handoff(plan, selection_manifest, data_manifest, protocol):
    if plan["mode"] != "full":
        return
    reserved = data_manifest["plan"]["reserved_final"]
    # Khong cho sua nham budget/split da khoa trong mot lan chay final.
    if (plan["test_layouts"] != {k: reserved[k] for k in ("first_layout", "layouts")}
            or plan["public_counts"] != reserved["public_counts"]
            or plan["seen_public_counts"] != data_manifest["plan"]["public_counts"]
            or plan["unseen_public_counts"] != [6]
            or plan["full_budget"] != selection_manifest["plan"]["full_budget"]
            or plan["short_budget"] != protocol["budget_selection"]["chosen_short_budget"]
            or any(plan[k] != data_manifest["plan"][k] for k in
                   ("cases_per_layout_K", "power_dbm_range", "dep_range"))):
        raise ValueError("Final split, case distribution or budgets differ from the frozen handoff")


def preflight(repo, mode):
    root = Path(repo).resolve()
    source = read(HERE / "source_manifest.json")
    for row in source["files"]:
        path = root / row["path"]
        if not path.is_file() or file_hash(path, True) != row["sha256_text_lf"]:
            raise ValueError(f"Pinned dependency missing or changed: {path}")
    runtime, _ = load_runtime(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = make_plan(mode)
    selection = root / p["selection_path"]
    sm = checked(selection / "manifest.json")
    sig = sm["manifest_sha256"]
    if (sig != p["selection_manifest_sha256"] or identity({k: v for k, v in sm.items() if k != "manifest_sha256"}) != sig
            or sm["plan"]["mode"] != "full"):
        raise ValueError("Expected the reviewed full step-5 Windows selection")
    verify_selection_inventory(selection, sig)
    for name in ("summary.json", "checks.json", "verification.json", "replay.json"):
        value = checked(selection / name)
        if value["manifest_sha256"] != sig or not value["completed"]:
            raise ValueError("Step-5 verification/replay is incomplete")
    protocol = require_protocol(sm, selection)
    if (protocol["protocol_sha256"] != p["selection_protocol_sha256"] or protocol["final_test_used"]
            or protocol["audit_used_for_selection"] or protocol["budget_selection"]["chosen_short_budget"] != 150):
        raise ValueError("Frozen model/delta/budget handoff differs from the reviewed protocol")
    training = root / sm["plan"]["training_path"]
    tm = checked(training / "manifest.json")
    if tm["run_manifest_sha256"] != protocol["training_manifest_sha256"]:
        raise ValueError("Training identity differs from frozen selection")
    verify_training_inventory(training, tm["run_manifest_sha256"])
    data = load_dataset(runtime, root / sm["plan"]["dataset_path"], protocol["dataset_sha256"])
    validate_final_handoff(p, sm, data["manifest"], protocol)
    if tm["normalizer"] != sm["normalizer"] or identity(tm["normalizer"]) != protocol["normalizer_sha256"]:
        raise ValueError("Train-only normalizer changed")
    candidates = checked(training / "models.json")["candidates"]
    for kind, ref in protocol["selected_models"].items():
        if (ref["kind"] != kind or ref["delta"] != .005 or candidates[ref["checkpoint_id"]] !=
                {k: v for k, v in ref.items() if k not in ("id", "checkpoint_id", "delta")}):
            raise ValueError("Selected checkpoint/delta differs from the completed training pool")
        if file_hash(training / ref["path"]) != ref["sha256"]:
            raise ValueError("Selected weights changed")
    reserved = data["manifest"]["plan"]["reserved_final"]
    if reserved != {"first_layout": 22000, "layouts": 40, "public_counts": [2, 3, 4, 5, 6], "generated": False}:
        raise ValueError("Reserved-final declaration changed")
    forbidden = {r["layout_id"] for rows in data["views"].values() for r in rows}
    if forbidden & {j["layout_id"] for j in jobs(p)}:
        raise ValueError("Benchmark layouts overlap train/validation")
    if mode == "check" and {j["layout_id"] for j in jobs(p)} & set(range(22000, 22040)):
        raise ValueError("Diagnostic mode cannot use final layouts")
    protected = protected_inventory(root)
    manifest = {"schema": p["schema"], "plan": p, "source_commit": source["source_commit"],
        "source_manifest_sha256": identity(source), "package_hashes": package_hashes(),
        "selection_manifest_sha256": sig, "protocol": protocol,
        "selection_inventory_sha256": file_hash(selection / "inventory.json"),
        "training_manifest_sha256": tm["run_manifest_sha256"], "dataset_sha256": protocol["dataset_sha256"],
        "normalizer": tm["normalizer"], "profile": protocol["profile"], "groups": jobs(p), "counts": counts(p),
        "root_seed": root_seed(runtime),
        "protected_file_count": len(protected), "protected_inventory_sha256": identity(protected),
        "environment": {"python": platform.python_version(), "platform": platform.system(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
        "new_training_runs": 0, "optimizer_steps": 0, "new_label_rows": 0,
        "test_used_for_selection": False, "reserved_final_enabled": mode == "full"}
    manifest["manifest_sha256"] = identity(manifest)
    return runtime, manifest, {"training": training, "training_manifest": tm}, protected
