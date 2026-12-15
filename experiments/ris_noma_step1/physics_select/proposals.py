"""Freeze all network allocations before generating any selection bank."""
from pathlib import Path
import numpy as np
from physics_train.predict import load_model, predict_rows
from .design import group_rows
from .io import cached, immutable, identity, load, save


def variant_id(checkpoint_id, delta):
    return f"{checkpoint_id}_d{round(delta * 10000):04d}"


def calibrated(allocation, delta, bounds):
    a = np.asarray(allocation, np.float64).copy()
    old = a[0]
    # Giam mb trong can rieng cua scenario; giu ty le public va tong simplex.
    a[0] = max(float(bounds[0][0]), old - delta)
    a[1:-1] *= (1 - a[0]) / (1 - old)
    if abs(a[:-1].sum() - 1) > 1e-12:
        raise ArithmeticError("Calibration changed total power")
    return a.tolist()


def order_of(row):
    return np.argsort(np.asarray(row["graph"]["node_raw"])[1:, 9], kind="stable").astype(int).tolist()


def freeze_proposals(runtime, manifest, inputs, output, notify=print):
    root, signature = Path(output), manifest["manifest_sha256"]
    variants = {}
    predictions = {}
    for key, ref in sorted(manifest["candidate_checkpoints"].items()):
        path = root / "inference" / (key + ".json")
        saved = cached(path, signature)
        reused = saved is not None
        if saved is None:
            model, ckpt = load_model(runtime, inputs["training"] / ref["path"], inputs["training_manifest"])
            rows, metric = predict_rows(runtime, model, inputs["rows"], inputs["training_manifest"])
            saved = {"manifest_sha256": signature, "checkpoint_id": key, "checkpoint_sha256": ref["sha256"],
                     "rows": rows, "regression_metrics": metric}
            save(path, saved)
        if saved["checkpoint_sha256"] != ref["sha256"] or [r["scenario_id"] for r in saved["rows"]] != [r["scenario_id"] for r in inputs["rows"]]:
            raise ValueError("Inference cache belongs to another checkpoint or split")
        predictions[key] = {r["scenario_id"]: r["allocation_original_id"] for r in saved["rows"]}
        for delta in manifest["plan"]["deltas"]:
            vid = variant_id(key, delta)
            variants[vid] = {"id": vid, "checkpoint_id": key, "delta": delta, **ref}
        notify(f"Inference: {key} ({'cache' if reused else 'new'})", flush=True)
    freezes = {}
    for gid, rows in group_rows(inputs["rows"]).items():
        cases = []
        order = order_of(rows[0])
        for row in rows:
            if order_of(row) != order:
                raise ValueError("SIC order changed inside one saved group")
            allocations = {vid: calibrated(predictions[v["checkpoint_id"]][row["scenario_id"]], v["delta"],
                                           row["graph"]["physical_bounds"]) for vid, v in variants.items()}
            cases.append({"scenario_id": row["scenario_id"], "power_dbm": row["power_dbm"], "xi": row["xi"],
                          "physical_bounds": row["graph"]["physical_bounds"], "allocations": allocations})
        value = {"manifest_sha256": signature, "group_id": gid, "order": order, "cases": cases}
        immutable(root / "proposals" / (gid + ".json"), value, signature)
        freezes[gid] = identity(value)
    frozen = {"manifest_sha256": signature, "variants": variants, "groups": freezes,
              "proposals_sha256": identity({"variants": variants, "groups": freezes})}
    immutable(root / "proposals.json", frozen, signature)
    return frozen


def require_proposals(output, signature):
    value = load(Path(output) / "proposals.json", signature)
    if value["proposals_sha256"] != identity({"variants": value["variants"], "groups": value["groups"]}):
        raise ValueError("Candidate freeze changed")
    return value


def proposal_group(output, signature, gid):
    frozen = require_proposals(output, signature)
    value = load(Path(output) / "proposals" / (gid + ".json"), signature)
    if identity(value) != frozen["groups"][gid]:
        raise ValueError("Allocation group changed after its global freeze")
    return value
