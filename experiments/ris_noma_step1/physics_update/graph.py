"""Versioned graphs and train-only normalization with per-scenario head bounds."""
from copy import deepcopy
import hashlib
import json
import numpy as np
from .radio import allocation_domain
from .allocations import physical_vector


SCHEMA = "statistical_sic_graph_physics_update_v1"


def profile_signature(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def scenario_signature(c, layout, order, xi, profile):
    # So mau cua bank khong doi scenario; power, target, layout va model thi co.
    settings = {k: v for k, v in c.items() if k != "n_fading"}
    record = {"config": settings, "loss_ar": float(layout.loss_ar), "loss_ru": np.asarray(layout.loss_ru).tolist(),
              "receiver_xy": np.asarray(layout.receiver_xy).tolist(), "order": list(map(int, order)),
              "xi": float(xi), "profile": profile_signature(profile)}
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def statistical_graph(runtime, c, layout, bank, order, xi, profile):
    domain = allocation_domain(c, layout, profile).require_nonempty()
    new = deepcopy(c)
    new["bounds"] = {"mb": [domain.mb.lower, domain.mb.upper], "s": [domain.s.lower, domain.s.upper]}
    graph = runtime.module("multik_graph").statistical_graph(new, layout, bank, order, xi)
    graph.update(schema=SCHEMA, physics_profile_sha256=profile_signature(profile), physical_bounds=domain.array().tolist())
    return graph


def validate_graph(runtime, graph):
    k = runtime.module("multik_graph").validate_graph(graph)
    b = np.asarray(graph.get("physical_bounds"), dtype=np.float64)
    if graph.get("schema") != SCHEMA or not graph.get("physics_profile_sha256"):
        raise ValueError("Legacy and updated graph schemas cannot be silently mixed")
    if b.shape != (2, 2) or not np.all(np.isfinite(b)) or np.any(b[:, 0] > b[:, 1]):
        raise ValueError("Invalid scenario head intervals")
    if not np.array_equal(np.asarray(graph["global_raw"])[11:15], b.ravel()):
        raise ValueError("Global bound features disagree with the physical head bounds")
    return k


def fit_normalizer(runtime, training_graphs, *, split):
    # split bat buoc de tranh vo tinh fit lai tren validation hay test.
    if split != "train" or not training_graphs:
        raise ValueError("Normalizer fitting requires nonempty train graphs only")
    for graph in training_graphs:
        validate_graph(runtime, graph)
    signatures = {g["physics_profile_sha256"] for g in training_graphs}
    if len(signatures) != 1:
        raise ValueError("Mixed physics profiles in one normalizer")
    normalizer = runtime.module("multik_graph").fit_normalizer(training_graphs)
    return {**normalizer, "schema": SCHEMA, "physics_profile_sha256": signatures.pop(), "fit_split": "train"}


def pack_graphs(runtime, graphs, normalizer, targets=None):
    if not graphs or normalizer.get("schema") != SCHEMA or normalizer.get("fit_split") != "train":
        raise ValueError("Need updated graphs and a train-fitted updated normalizer")
    for graph in graphs:
        validate_graph(runtime, graph)
        if graph["physics_profile_sha256"] != normalizer["physics_profile_sha256"]:
            raise ValueError("Graph and normalizer physics profiles differ")
    data = runtime.module("multik_graph").pack_graphs(graphs, normalizer, targets)
    data["physical_bounds"] = np.asarray([g["physical_bounds"] for g in graphs], dtype=np.float64)
    if targets is not None:
        # Nhan giu float64; khong qua buoc lam tron float32 cua packer ke thua.
        data["target"] = np.zeros((len(graphs), data["node"].shape[1] + 1), dtype=np.float64)
        for i, (graph, values) in enumerate(zip(graphs, targets)):
            a = physical_vector(values, graph["n_public"])
            b = np.asarray(graph["physical_bounds"])
            if not b[0, 0] - 1e-13 <= a[0] <= b[0, 1] + 1e-13 or not b[1, 0] - 1e-13 <= a[-1] <= b[1, 1] + 1e-13:
                raise ValueError("Updated target outside its scenario intervals")
            data["target"][i, :len(a) - 1], data["target"][i, -1] = a[:-1], a[-1]
    return data

