"""Observe messages on real edges and measure their effect on node states."""
import torch

from physics_data.v2.layouts import COUNTS, require
from physics_train.io import tensor_identity
from compact12.features import pack, predict


def forward(model, batch, silence):
    """Intervene only at the message output, leaving node features, weights and pooling intact."""
    hooks, layers = [], []
    width = model.hidden

    def attach(layer, record):
        def message(module, args, out):
            require('edge' not in record, 'Message module called twice in one layer')
            # A forward hook can replace a layer output.
            # Returning None leaves its normal value intact.
            value = torch.zeros_like(out) if silence else out
            record['edge'] = value.detach().clone()
            return value if silence else None

        def before_update(module, args):
            # The update input concatenates the node state, mean incoming message
            # and context. Only the middle block carries the aggregated messages.
            joined, = args
            require(joined.shape[-1] == 3*width, 'Unexpected node update layout')
            record['node'] = joined[:, :, :width].detach().clone()
            record['incoming'] = joined[:, :, width:2*width].detach().clone()

        def output(module, args, out):
            record['hidden'] = out.detach().clone()

        # Record edge messages, the inputs to the update and the node states after the update.
        hooks.append(layer.message.register_forward_hook(message))
        hooks.append(layer.update.register_forward_pre_hook(before_update))
        hooks.append(layer.register_forward_hook(output))

    try:
        for layer in model.layers:
            layers.append({})
            attach(layer, layers[-1])
        y = model(**batch)
    finally:
        # Remove all temporary hooks even if a forward pass raises an exception.
        for handle in hooks:
            handle.remove()

    for record in layers:
        require(set(record) == {'node','edge','incoming','hidden'}, 'Incomplete layer observations')
        for key, tensor in record.items():
            mask = batch['edge_mask' if key == 'edge' else 'node_mask']
            require(tensor.shape == (*mask.shape, width) and bool(torch.isfinite(tensor).all()),
                    'Nonfinite tensor or unexpected mask')
        if silence:
            require(not bool(record['edge'].any()) and not bool(record['incoming'].any()),
                    'Disabled messages still reached the node update')
    return y, layers


def rms(tensor):
    # Square in float64. A tiny float32 message can be nonzero while its square rounds to zero.
    return float(tensor.double().square().mean().sqrt())


def magnitude(on, off, batch, k, layer):
    # Select real receivers and directed edges for this K. Padding would bias the RMS downward.
    selected = batch['node_mask'].sum(1) == k+1
    edges = selected[:,None] & batch['edge_mask']
    nodes = selected[:,None] & batch['node_mask']
    m = on['edge'][edges].double()
    a = on['incoming'][nodes].double()
    x = on['node'][nodes].double()
    # A nonzero edge message may still be too small to change a stored node state. Compare the
    # resulting hidden states directly instead of judging impact from the message count alone.
    diff = on['hidden'][nodes].double() - off['hidden'][nodes].double()
    require(int(selected.sum()) == 128 and len(m) == 128*k*(k+1) and len(a) == 128*(k+1),
            'Miscounted real nodes or edges')
    return dict(k=k, layer=layer, inputs=int(selected.sum()), edges=len(m), nodes=len(a),
                width=m.shape[-1], nonzero_vectors=int((m!=0).any(dim=1).sum()),
                message_rms=rms(m), message_abs_max=float(m.abs().max()),
                max_component_span=float((m.max(dim=0).values-m.min(dim=0).values).max()),
                incoming_rms=rms(a), node_input_rms=rms(x),
                incoming_to_node_rms=rms(a)/rms(x) if rms(x) else None,
                hidden_change_abs_max=float(diff.abs().max()),
                silenced_incoming_abs_max=float(off['incoming'][nodes].double().abs().max()))


@torch.inference_mode()
def measure(rt, model, graphs, norm, expected):
    model.eval()
    require(model.kind == 'gnn' and model.hidden == 32 and len(model.layers) == 2,
            'Expected the two-layer T10 GNN')
    batch = pack(rt, graphs, norm)
    before = tensor_identity(model.state_dict())
    original_inputs = tensor_identity(batch)
    require(before == expected, 'Wrong GNN state')
    # Change one factor between forward passes. The batch and weights are held fixed.
    normal, active = forward(model, batch, False)
    muted, silent = forward(model, batch, True)
    # Rerun without hooks and independently disable all edges with the mask. The first
    # result should match the active pass and the second should match the muted pass.
    restored = model(**batch)
    disabled = model(**dict(batch, edge_mask=torch.zeros_like(batch['edge_mask'])))
    require(torch.equal(normal, restored) and torch.equal(muted, disabled),
            'A hook changed normal prediction or failed to block all messages')
    unpack = rt.module('multik_graph').unpack_predictions
    outputs = {'on':unpack(normal.numpy(),graphs), 'off':unpack(muted.numpy(),graphs)}
    control = predict(rt, model, graphs, norm, silence=True)
    require(all((x == y).all() for x,y in zip(outputs['off'],control,strict=True)),
            'T05 silence control and T12 disagree')
    # Check that neither the input tensors nor the parameters changed during the comparison.
    require(before == tensor_identity(model.state_dict()) and original_inputs == tensor_identity(batch),
            'Weights or graph tensors changed during the comparison')
    sizes = [magnitude(a,b,batch,k,j) for k in COUNTS
             for j,(a,b) in enumerate(zip(active,silent,strict=True),1)]
    return outputs, sizes
