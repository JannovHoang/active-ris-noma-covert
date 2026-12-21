"""Compare a message-passing GNN with a pooled MLP using the same power decoder."""
import torch
from torch import nn
from physics_update.models import DynamicPowerHead, allocation_loss


class AllocationNetwork(nn.Module):
    """Map a batch of user graphs to Bob, public-user and RIS power shares."""
    def __init__(self,runtime,kind,hidden=32,layers=2,mlp_inner=112):
        super().__init__()
        if kind not in ('gnn','mlp'):
            raise ValueError('Unexpected architecture')
        # The archived runtime supplies the original message and pointwise layers.
        # Both networks below learn fresh encoders for the smaller feature set.
        graph=runtime.module('multik_models')
        mlp=runtime.module('multik_learning_models')
        dense=mlp.dense_network
        # Encode the 12 global features once per graph. The default context has 32 values.
        self.global_encoder=dense([12,hidden],final_relu=True)
        # Each node receives 12 local and 32 shared features. It produces a 32-value embedding.
        self.node_encoder=dense([12+hidden,hidden],final_relu=True)
        if kind=='gnn':
            # Each directed edge uses 32 source values, 32 destination values and 2 SIC flags.
            # VariableMessageLayer averages incoming messages per destination and applies a
            # residual update to the node state using that mean and the case context.
            self.layers=nn.ModuleList([graph.VariableMessageLayer(hidden) for _ in range(layers)])
        # bob_head outputs two scores, one for Bob's share m_b and one for the RIS share s.
        self.bob_head=dense([3*hidden,hidden,2])
        # One shared head scores each real public user. Its parameter count is independent of K.
        self.public_head=dense([4*hidden,hidden,1])
        if kind=='mlp':
            # PointwiseLayer applies a 32 -> 112 -> 32 residual block independently to each node.
            # It ignores the edges. Users share information later through the pooled readout.
            self.layers=nn.ModuleList([mlp.PointwiseLayer(hidden,mlp_inner) for _ in range(layers)])
        self.power_head=DynamicPowerHead()
        self.kind,self.hidden,self.layer_count,self.mlp_inner=kind,hidden,layers,mlp_inner

    def forward(self, node, global_features, edge_index, edge_attr, physical_bounds, node_mask=None, edge_mask=None):
        # b counts graphs and n counts padded node slots. Each graph starts with Bob at index 0.
        b, n, d = node.shape
        if n < 2 or d != 12 or global_features.shape != (b, 12):
            raise ValueError("Need Bob plus public nodes and the 12/12 feature schema")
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
        # An active edge must connect two real nodes. A padding index may still be in range.
        valid = torch.gather(node_mask, 1, edge_index[:, 0]) & torch.gather(node_mask, 1, edge_index[:, 1])
        if bool((edge_mask & ~valid).any()):
            raise ValueError("Active edge touches padding")
        # context has shape [b, 32]. Expand it over nodes without mixing cases in the batch.
        context = self.global_encoder(global_features)
        h = self.node_encoder(torch.cat([node, context[:, None].expand(-1, n, -1)], dim=-1))
        # Mask after the affine layer because its bias can make a zero-padded row nonzero.
        h = h * node_mask.unsqueeze(-1)
        # The default model applies two updates. The GNN aggregates messages at each layer.
        # The pooled MLP applies its node-wise blocks using the same batch interface.
        for layer in self.layers:
            h = layer(h, context, edge_index, edge_attr, node_mask, edge_mask)
        # Average real nodes within each graph, including Bob. Padding contributes to
        # neither the sum nor the divisor. The result is a 32-vector even when K changes.
        pool = h.sum(1) / node_mask.sum(1, keepdim=True)
        bob = h[:, 0]
        # Concatenate Bob, the graph mean and the case context to form 96 inputs.
        logits = self.bob_head(torch.cat([bob, pool, context], dim=-1))
        # Append each public user's own embedding to these three summaries, giving 128 inputs.
        # This shared head can score the sixth user even though training stopped at K=5.
        shared = torch.cat([h[:, 1:], bob[:, None].expand(-1, n - 1, -1),
                            pool[:, None].expand(-1, n - 1, -1), context[:, None].expand(-1, n - 1, -1)], dim=-1)
        public = self.public_head(shared).squeeze(-1)
        # DynamicPowerHead in physics_update/models.py maps each raw score z to its own
        # interval using lower + (upper - lower) * sigmoid(z). It uses the true m_b cap even
        # for K=6. A masked softmax splits 1 - m_b among real public users. The result ends
        # with s. These bounds alone do not guarantee DEP, public QoS or Bob's outage limit.
        return self.power_head(logits[:, 0], public, logits[:, 1], node_mask[:, 1:], physical_bounds)


