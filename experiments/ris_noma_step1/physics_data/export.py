"""Learning views exclude audit data; audit-failed selections remain labels."""
from pathlib import Path
from physics_update.graph import fit_normalizer, pack_graphs, SCHEMA
from .storage import cached, file_hash, identity, immutable


def learning_record(job, case, selected):
    proposal = next((p for p in case["proposals"] if p["id"] == selected), None)
    return {"scenario_id": case["scenario_id"], "split": job["split"], "layout_id": job["layout_id"],
            "n_public": job["n_public"], "power_dbm": case["power_dbm"], "xi": case["xi"],
            "graph": case["graph"], "label_available": proposal is not None,
            "allocation_original_id": proposal["allocation_original_id"] if proposal else None,
            "selected_id": selected}


def normalized_training_inputs(runtime, views):
    # Fit tren input TRAIN, khong can nhan va khong nhin bat ky audit outcome nao.
    training = views["train"]
    value = fit_normalizer(runtime, [r["graph"] for r in training], split="train")
    value["source_scenario_ids_sha256"] = identity([r["scenario_id"] for r in training])
    value["includes_train_inputs_without_selected_labels"] = True
    return value


def expected_exports(runtime, manifest, views, ledger):
    signature = manifest["manifest_sha256"]
    normalizer = normalized_training_inputs(runtime, views)
    normalized = {"manifest_sha256": signature, **normalizer}
    index = {"manifest_sha256": signature, "schema": manifest["schema"], "label_schema": "physics_update_v1",
             "audit_used_for_label_filter": False, "splits": {
                 split: {"scenario_ids": [r["scenario_id"] for r in rows if r["label_available"]],
                         "missing_label_ids": [r["scenario_id"] for r in rows if not r["label_available"]]}
                 for split, rows in views.items()}}
    old_schema = runtime.module("graph_data")
    schema = {"manifest_sha256": signature, "schema": manifest["schema"], "graph_schema": SCHEMA,
              "node_features": old_schema.NODE_FEATURES, "global_features": old_schema.GLOBAL_FEATURES,
              "edge_features": old_schema.EDGE_FEATURES, "node_order": "Bob, then public users by original ID",
              "target_order": "mb, public shares by original ID, s", "target_size": "K+2",
              "head_bounds": "Per-scenario float64 mb/s intervals; separate from normalized global features",
              "features_from": "search bank only", "raw_graph_sizes": True, "padding": "only when batching"}
    artifacts = {"normalizer.json": normalized, "learning_index.json": index, "feature_schema.json": schema,
                 "labels.json": {"manifest_sha256": signature, "schema": manifest["schema"],
                    "audit_used_for_label_filter": False, "records": ledger}}
    for split, rows in views.items():
        artifacts[f"graphs/{split}.json"] = {"manifest_sha256": signature, "schema": manifest["schema"],
                                               "graph_schema": SCHEMA, "split": split, "records": rows}
    return artifacts


def export_dataset(runtime, manifest, output, views, ledger):
    signature = manifest["manifest_sha256"]
    out = Path(output)
    # Bo bytes output khoi autocrlf: receipt van khop sau clone/checkout Windows.
    attrs = out / ".gitattributes"
    if attrs.exists() and attrs.read_bytes() != b"* -text\n":
        raise ValueError("Dataset byte-preservation attributes changed")
    attrs.write_bytes(b"* -text\n")
    artifacts = expected_exports(runtime, manifest, views, ledger)
    for name, value in artifacts.items():
        immutable(out / name, value, signature)
    receipts = {name: file_hash(out / name) for name in artifacts}
    receipts[".gitattributes"] = file_hash(attrs)
    value = {"manifest_sha256": signature, "schema": manifest["schema"], "dataset_sha256": identity(receipts),
             "files": receipts, "source_commit": manifest["source_commit"], "new_training_runs": 0,
             "audit_used_for_label_filter": False, "reserved_test_generated": False}
    immutable(out / "dataset.json", value, signature)
    return value


def verify_exports(runtime, manifest, output, views, ledger):
    signature = manifest["manifest_sha256"]
    artifacts = expected_exports(runtime, manifest, views, ledger)
    for name, value in artifacts.items():
        if cached(Path(output) / name, signature) != value:
            raise ValueError(f"Learning export differs from frozen selections/search inputs: {name}")
    dataset = cached(Path(output) / "dataset.json", signature)
    expected_names = set(artifacts) | {".gitattributes"}
    if dataset is None or set(dataset["files"]) != expected_names:
        raise ValueError("Dataset file inventory is incomplete")
    if (Path(output) / ".gitattributes").read_bytes() != b"* -text\n":
        raise ValueError("Dataset text bytes are not protected for Git checkout")
    for name, digest in dataset["files"].items():
        if file_hash(Path(output) / name) != digest:
            raise ValueError(f"Export checksum mismatch: {name}")
    if dataset["dataset_sha256"] != identity(dataset["files"]):
        raise ValueError("Dataset identity mismatch")
    # Kiem tra packer voi K khac nhau; padding khong duoc mang target/cong suat.
    selected = [r for rows in views.values() for r in rows if r["label_available"]]
    if selected:
        examples = [next(r for r in selected if r["n_public"] == k) for k in sorted({r["n_public"] for r in selected})]
        batch = pack_graphs(runtime, [r["graph"] for r in examples], artifacts["normalizer.json"],
                            [r["allocation_original_id"] for r in examples])
        import numpy as np
        assert batch["physical_bounds"].dtype == np.float64 and batch["target"].dtype == np.float64
        for i, row in enumerate(examples):
            k = row["n_public"]
            if not (batch["node_mask"][i, :k + 1].all() and not batch["node_mask"][i, k + 1:].any()
                    and np.all(batch["target"][i, k + 1:-1] == 0)):
                raise ValueError("Padding or target mask differs from the true K")
    return dataset["dataset_sha256"]
