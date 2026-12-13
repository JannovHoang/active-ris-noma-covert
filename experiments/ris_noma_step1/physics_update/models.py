"""MPNN and pooled MLP with the same trainable sizes and dynamic power heads."""
import torch
from torch import nn
from torch.nn import functional as F


class DynamicPowerHead(nn.Module):
    def forward(self, bob_logit, public_logits, s_logit, public_mask, physical_bounds):
        b = len(bob_logit)
        if physical_bounds.shape != (b, 2, 2) or physical_bounds.dtype != torch.float64:
            raise ValueError("physical_bounds must be float64 [batch, (mb,s), (lower,upper)]")
        if not bool(torch.isfinite(physical_bounds).all()) or bool((physical_bounds[:, :, 0] > physical_bounds[:, :, 1]).any()):
            raise ValueError("Empty or nonfinite head intervals")
        if public_mask.dtype != torch.bool or public_mask.shape != public_logits.shape or not bool(public_mask.any(-1).all()):
            raise ValueError("A head needs at least one real public user per graph")
        if bool((physical_bounds[:, 0, 0] < 0).any()) or bool((physical_bounds[:, 0, 1] >= 1).any()) or bool((physical_bounds[:, 1, 0] <= 0).any()) or bool((physical_bounds[:, 1, 1] >= 1).any()):
            raise ValueError("Invalid allocation head intervals")
        # Anh xa float64 tranh lam tron float32 vuot cap RF ngay tai can.
        # Cast van cho gradient quay ve cac weight float32 cua mang.
        bounds = physical_bounds
        fractions = torch.sigmoid(torch.stack([bob_logit, s_logit], -1).double())
        mapped = bounds[:, :, 0] + (bounds[:, :, 1] - bounds[:, :, 0]) * fractions
        weights = torch.softmax(public_logits.double().masked_fill(~public_mask, -torch.inf), dim=-1)
        public = (1 - mapped[:, 0, None]) * weights
        return torch.cat([mapped[:, :1], public, mapped[:, 1:]], dim=-1)


class AllocationNetwork(nn.Module):
    def __init__(self, runtime, kind, hidden=32, layers=2, mlp_inner=112):
        super().__init__()
        if kind not in ("gnn", "mlp"):
            raise ValueError("kind must be gnn or mlp")
        # Dung lai cac khoi da dong bang; chi thay head can theo scenario.
        old = runtime.module("multik_learning_models").build_model(
            kind, {"mb": [.05, .49], "s": [.05, .95]},
            {"hidden": hidden, "layers": layers, "mlp_inner": mlp_inner})
        for name in ("global_encoder", "node_encoder", "layers", "bob_head", "public_head"):
            setattr(self, name, getattr(old, name))
        self.power_head = DynamicPowerHead()
        self.kind, self.hidden, self.layer_count, self.mlp_inner = kind, hidden, layers, mlp_inner

    def forward(self, node, global_features, edge_index, edge_attr, physical_bounds, node_mask=None, edge_mask=None):
        b, n, d = node.shape
        if n < 2 or d != 15 or global_features.shape != (b, 24):
            raise ValueError("Need Bob plus public nodes and the 15/24 feature schema")
        if node_mask is None:
            node_mask = torch.ones((b, n), dtype=torch.bool, device=node.device)
        if edge_mask is None:
            edge_mask = torch.ones(edge_attr.shape[:2], dtype=torch.bool, device=node.device)
        if (node_mask.dtype != torch.bool or node_mask.shape != (b, n) or edge_mask.dtype != torch.bool
                or edge_mask.shape != edge_attr.shape[:2] or edge_index.shape != (b, 2, edge_attr.shape[1])
                or edge_attr.shape[-1] != 2 or not bool(node_mask[:, 0].all())
                or not bool((node_mask[:, 1:].sum(-1) > 0).all())):
            raise ValueError("Invalid masked graph dimensions")
        if bool((edge_index < 0).any()) or bool((edge_index >= n).any()):
            raise ValueError("Edge endpoint outside padded graph")
        valid = torch.gather(node_mask, 1, edge_index[:, 0]) & torch.gather(node_mask, 1, edge_index[:, 1])
        if bool((edge_mask & ~valid).any()):
            raise ValueError("Active edge touches padding")
        context = self.global_encoder(global_features)
        h = self.node_encoder(torch.cat([node, context[:, None].expand(-1, n, -1)], dim=-1))
        h = h * node_mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, context, edge_index, edge_attr, node_mask, edge_mask)
        pool = h.sum(1) / node_mask.sum(1, keepdim=True)
        bob = h[:, 0]
        logits = self.bob_head(torch.cat([bob, pool, context], dim=-1))
        shared = torch.cat([h[:, 1:], bob[:, None].expand(-1, n - 1, -1),
                            pool[:, None].expand(-1, n - 1, -1), context[:, None].expand(-1, n - 1, -1)], dim=-1)
        public = self.public_head(shared).squeeze(-1)
        return self.power_head(logits[:, 0], public, logits[:, 1], node_mask[:, 1:], physical_bounds)


def tensor_batch(data):
    return {k: torch.as_tensor(v, dtype=torch.long if k == "edge_index" else torch.bool
                              if k in ("node_mask", "edge_mask") else torch.float64
                              if k in ("physical_bounds", "target") else torch.float32)
            for k, v in data.items()}


def allocation_loss(prediction, target, node_mask):
    if prediction.ndim != 2 or prediction.shape != target.shape or node_mask.shape != (len(prediction), prediction.shape[1] - 1):
        raise ValueError("Invalid supervised-loss dimensions")
    mask = node_mask[:, 1:]
    if mask.dtype != torch.bool or not bool(mask.any(-1).all()):
        raise ValueError("Loss needs real public users")
    e2 = (prediction - target).square()
    # Tong trong so public van bang 2 cho moi K; chua co loss DEP/QoS/outage.
    return ((32 * e2[:, 0] + 2 * (e2[:, 1:-1] * mask).sum(-1) / mask.sum(-1) + e2[:, -1]) / 35).mean()


def import_archived_weights(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("format") != "nested_learning_checkpoint_7g_v1" or saved["model_kind"] != model.kind
            or saved.get("test_used_for_training_or_selection") is not False or saved.get("physical_gradient") is not False):
        raise ValueError("Unsupported archived checkpoint")
    state = dict(saved["state_dict"])
    if "power_head.intervals" not in state:
        raise ValueError("Expected the explicit legacy fixed-interval buffer")
    state.pop("power_head.intervals")  # Chi bo buffer can cu; KHONG bo bat ky weight nao.
    model.load_state_dict(state, strict=True)
    return saved


def checkpoint_metadata(model, profile_sha256, normalizer, *, label_schema):
    if normalizer.get("schema") != "statistical_sic_graph_physics_update_v1" or label_schema != "physics_update_v1":
        raise ValueError("Updated checkpoints require updated labels and normalizer")
    if normalizer.get("physics_profile_sha256") != profile_sha256:
        raise ValueError("Normalizer and checkpoint profiles differ")
    return {"format": "physics_update_learning_v1", "model_kind": model.kind, "physics_profile_sha256": profile_sha256,
            "label_schema": label_schema, "normalization": normalizer, "physical_gradient": False,
            "model_config": {"hidden": model.hidden, "layers": model.layer_count, "mlp_inner": model.mlp_inner},
            "parameters": sum(p.numel() for p in model.parameters())}

