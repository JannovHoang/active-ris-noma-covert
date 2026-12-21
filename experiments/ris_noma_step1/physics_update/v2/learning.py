"""Dữ liệu đầu vào có cận động. Giữ nguyên GNN, MLP và hàm mất mát."""
from copy import deepcopy
import numpy as np
import torch

from ..models import AllocationNetwork, allocation_loss, tensor_batch
from ..allocations import physical_vector
from .scenario import P, PROFILE

SCHEMA = "statistical_sic_graph_v2"


def graph_for(e, split):
    if e.bank.role != "search" or split not in ("train", "validation", "test"):
        raise ValueError("Graph requires a fixed search bank and a recognized split")
    builder = e.rt.module("multik_graph")
    g = builder.statistical_graph(e.c, e.layout, e.bank, e.order, e.xi)
    g.update(schema=SCHEMA, profile=PROFILE, split=split, layout_id=e.c["layout_id"],
             case_index=e.case["case_index"], order=e.order.tolist(), physical_bounds=e.domain.array().tolist())
    validate(e.rt, g)
    return g


def validate(rt, graph):
    k = rt.module("multik_graph").validate_graph(graph)
    if graph.get("schema") != SCHEMA or graph.get("profile") != PROFILE:
        raise ValueError("Incompatible graph or physical parameters")
    b = np.array(graph["physical_bounds"], dtype=np.float64)
    if (b.shape != (2, 2) or not np.isfinite(b).all() or (b[:, 0] > b[:, 1]).any()
            or not (0 < b[0, 0] <= b[0, 1] < .5 and 0 < b[1, 0] <= b[1, 1] < 1.)):
        raise ValueError("Graph contains invalid share bounds")
    np.testing.assert_array_equal(graph["global_raw"][11:15], b.ravel())
    np.testing.assert_array_equal(np.argsort(np.array(graph["node_raw"])[1:, 9]), graph["order"])
    return k


def normalizer(rt, graphs):
    if not graphs or any(g["split"] != "train" for g in graphs):
        raise ValueError("Fit the normalizer on all training inputs only")
    for g in graphs:
        if validate(rt, g) not in P["splits"]["train"]["K"]:
            raise ValueError("Unsupported K for training")
    norm = rt.module("multik_graph").fit_normalizer(graphs)
    return dict(norm, schema=SCHEMA, profile=PROFILE, fit_split="train")


def pack(rt, graphs, norm, targets=None):
    if (norm.get("profile"), norm.get("schema"), norm.get("fit_split")) != (PROFILE, SCHEMA, "train"):
        raise ValueError("Invalid v2 normalization")
    for g in graphs:
        validate(rt, g)
    data = rt.module("multik_graph").pack_graphs(graphs, norm)
    data["physical_bounds"] = np.array([g["physical_bounds"] for g in graphs], np.float64)
    if targets is not None:
        target = np.zeros((len(graphs), data["node"].shape[1] + 1), np.float64)
        for i, (graph, values) in enumerate(zip(graphs, targets, strict=True)):
            y = physical_vector(values, graph["n_public"])
            bounds = data["physical_bounds"][i]
            if np.any(y[[0,-1]] < bounds[:,0]-1e-14) or np.any(y[[0,-1]] > bounds[:,1]+1e-14):
                raise ValueError("Training label outside physical domain")
            target[i, :len(y)-1], target[i, -1] = y[:-1], y[-1]
        data["target"] = target
    return tensor_batch(data)


def predict(rt, model, graphs, norm, *, silence=False):
    """Cùng trọng số, cùng đầu vào. Chỉ đặt các thông điệp GNN về 0 khi đối chứng."""
    batch = pack(rt, graphs, norm)
    model.eval()
    handles = []
    try:
        if silence:
            if model.kind != "gnn":
                raise ValueError("Message control only applies to GNN")
            for layer in model.layers:
                handles.append(layer.message.register_forward_hook(lambda m, i, out: torch.zeros_like(out)))
        with torch.inference_mode():
            out = model(**batch).numpy()
    finally:
        for handle in handles:
            handle.remove()
    return rt.module("multik_graph").unpack_predictions(out, graphs)


def fit(rt, kind, seed, train, validation, *, epochs=200):
    """Một lần huấn luyện. Mỗi dòng chứa graph và label (có thể là None)."""
    if seed not in P["train_seeds"] or kind not in ("gnn", "mlp") or not 1 <= epochs <= 200:
        raise ValueError("Unexpected training recipe")
    if set(r["graph"]["layout_id"] for r in train) & set(r["graph"]["layout_id"] for r in validation):
        raise ValueError("Train and validation layouts overlap")
    norm = normalizer(rt, [r["graph"] for r in train])

    def labeled(rows, split):
        if any(r["graph"]["split"] != split for r in rows):
            raise ValueError("Wrong split")
        selected = [r for r in rows if r["label"] is not None]
        if not selected:
            raise ValueError(f"No selected labels in {split}")
        batch = pack(rt, [r["graph"] for r in selected], norm, [r["label"] for r in selected])
        target = batch.pop("target")
        return batch, target

    x, y = labeled(train, "train")
    xv, yv = labeled(validation, "validation")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AllocationNetwork(rt, kind, hidden=32, layers=2, mlp_inner=112)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    history, saved = [], {}
    best, best_epoch = float("inf"), None
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            permutation = rng.permutation(len(y))
            for start in range(0, len(y), 32):
                indices = permutation[start:start+32]
                part = {key: tensor[indices] for key, tensor in x.items()}
                optimizer.zero_grad(set_to_none=True)
                loss = allocation_loss(model(**part), y[indices], part["node_mask"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            tr = float(allocation_loss(model(**x), y, x["node_mask"]))
            val = float(allocation_loss(model(**xv), yv, xv["node_mask"]))
        if not np.isfinite([tr, val]).all():
            raise FloatingPointError("Nonfinite loss")
        history.append(dict(kind=kind, seed=seed, epoch=epoch, train_weighted_loss=tr,
                            validation_weighted_loss=val))
        if epoch in (20, 50, 100, 150, 200):
            saved[epoch] = deepcopy(model.state_dict())
        if epoch and val < best:
            best, best_epoch = val, epoch
            saved["best"] = deepcopy(model.state_dict())
    model.load_state_dict(saved["best"])
    return model, norm, history, saved, best_epoch
