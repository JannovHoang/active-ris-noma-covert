"""Build 12-12-2 network inputs from the original v2 graphs without rewriting T09."""
import numpy as np
import torch
from physics_update.allocations import physical_vector
from physics_update.models import tensor_batch
from physics_update.v2.learning import graph_for, validate
from physics_update.v2.scenario import PROFILE, P
from physics_data.v2.layouts import require

SCHEMA = 'ris_noma_compact12_v1'
# Node zero is Bob. Each other row describes one public receiver in its original user
# order. The SIC rank records the decoding order independently of the row position.
NODE = ('is_bob', 'is_public', 'ris_relative_x_over_100m', 'ris_relative_y_over_100m',
        'log10_loss_ru', 'qos_public_bit_s_hz', 'sic_rank_over_K_plus_1',
        'log10_mean_signal_gain_tilde', 'signal_gain_cv', 'log10_mean_noise_gain_tilde',
        'noise_gain_cv', 'signal_noise_correlation')
# These 12 values describe one scenario. xi is the required DEP. The power logs
# use watts. Keep s_max as a feature because it varies with the available power.
GLOBAL = ('xi', 'log10_total_power_w', 'log10_p0_w', 'log10_loss_rw', 's_max',
          'n_public', 'log10_mean_h_ar_power', 'willie_log10_mean_signal_gain_tilde',
          'willie_signal_gain_cv', 'willie_log10_mean_noise_gain_tilde',
          'willie_noise_gain_cv', 'willie_signal_noise_correlation')
# For i -> j, the two flags describe how receiver j treats stream i during SIC.
EDGE = ('source_stream_decoded_at_destination', 'source_stream_interferes_at_destination')
# The three node fields and eleven global fields below are constant in this experiment.
# Check their values when loading a graph so a change of physical assumptions is visible.
NODE_FIXED = ('log10_receiver_noise_w', 'target_rate_bit_s_hz', 'target_sinr_linear')
GLOBAL_FIXED = ('kappa', 'n_ris', 'rician_k', 'log10_loss_ar', 'log10_ris_noise_w',
                'log10_willie_noise_w', 'bob_outage_max', 'mb_min', 's_min',
                'log10_circuit_ps_w', 'log10_circuit_pdc_w')


def specification():
    # The four limits travel separately as two intervals, one for m_b and one for s.
    return dict(schema=SCHEMA, node=list(NODE), system=list(GLOBAL), edge=list(EDGE),
                dimensions=[12,12,2], physical_bounds=['mb_min','mb_max','s_min','s_max'])


def columns(rt):
    builder = rt.module('multik_graph')
    nodes, shared = builder.NODE_FEATURES, builder.GLOBAL_FEATURES
    # T09 stores 15 node and 24 global columns. Resolve indices by name to protect column order.
    require(len(nodes)==15 and set(nodes)==set(NODE+NODE_FIXED) and len(shared)==24
            and set(shared)==set(GLOBAL+GLOBAL_FIXED+('mb_max',))
            and tuple(builder.EDGE_FEATURES)==EDGE, 'Unexpected T09 graph schema')
    # Unlike the fixed fields, mb_max varies with K. Standardizing it would put K=6 far outside
    # the training range. Exclude it from both encoders for every K. The decoder still uses it.
    return ([nodes.index(n) for n in NODE], [shared.index(n) for n in GLOBAL],
            [nodes.index(n) for n in NODE_FIXED], [shared.index(n) for n in GLOBAL_FIXED])


def normalizer(rt, graphs):
    """Fit scaling statistics on all 2,048 training graphs, including the two without PSO labels."""
    require(len(graphs)==2048 and all(g['split']=='train' and
            validate(rt,g) in P['splits']['train']['K'] for g in graphs), 'Training inputs required')
    i,j,f,h=columns(rt)
    # Each real receiver contributes a row to the node statistics. Each graph contributes
    # one row to the global statistics, regardless of its number of public users.
    nodes=np.concatenate([g['node_raw'] for g in graphs])
    shared=np.asarray([g['global_raw'] for g in graphs],float)
    def stats(x):
        x=np.ascontiguousarray(x,dtype=np.float64)
        # The population standard deviation (ddof=0) is computed column by column.
        scale=x.std(axis=0,ddof=0)
        require(x.shape[1]==12 and np.isfinite(x).all() and np.all(scale>1.e-12),
                'A selected column is constant or non-finite')
        return dict(mean=x.mean(0).tolist(),scale=scale.tolist())
    # Check the ranges of the discarded constants before storing their reference values.
    require(np.all(np.ptp(nodes[:,f],axis=0)<1.e-12) and
            np.all(np.ptp(shared[:,h],axis=0)<1.e-12), 'Former constants vary: inspect physics')
    return dict(schema=SCHEMA, profile=PROFILE, features=specification(), fit_split='train',
                training_graph_count=len(graphs), training_node_count=len(nodes),
                training_public_counts=sorted({g['n_public'] for g in graphs}),
                fixed_node=nodes[0,f].tolist(),fixed_global=shared[0,h].tolist(),
                node=stats(nodes[:,i]), **{'global':stats(shared[:,j])})


def pack(rt,graphs,norm,targets=None):
    """Select the feature columns, standardize them and pass the original bounds to the decoder."""
    require(graphs and norm.get('schema')==SCHEMA and norm.get('profile')==PROFILE and
            norm.get('features')==specification() and norm.get('fit_split')=='train'
            and norm.get('training_graph_count')==2048,'Wrong 12-12-2 normalizer')
    i,j,f,h=columns(rt)
    ks=[validate(rt,g) for g in graphs]
    # A batch uses the largest graph as its padded size. Smaller graphs have masked slots.
    b,n=len(graphs),max(ks)+1
    # Each ordered pair of distinct receivers defines an edge. A graph with K=6 has 7*6=42.
    e=n*(n-1)
    # B is the batch size. The node tensor has shape [B, n, 12] and the edge tensor [B, e, 2].
    # Keep physical_bounds in float64 so the decoder can enforce each scenario's true limits.
    x={'node':np.zeros((b,n,12),np.float32),'global_features':np.zeros((b,12),np.float32),
       'edge_index':np.zeros((b,2,e),np.int64),'edge_attr':np.zeros((b,e,2),np.float32),
       'node_mask':np.zeros((b,n),bool),'edge_mask':np.zeros((b,e),bool),
       'physical_bounds':np.asarray([g['physical_bounds'] for g in graphs],np.float64)}
    if targets is not None:
        require(len(targets)==b,'Incorrect number of PSO targets')
        x['target']=np.zeros((b,n+1),np.float64)
    mn,sn=(np.asarray(norm['node'][v]) for v in ('mean','scale'))
    mg,sg=(np.asarray(norm['global'][v]) for v in ('mean','scale'))
    for t,(k,g) in enumerate(zip(ks,graphs,strict=True)):
        # For this graph, only the first u nodes and v
        # edges are real. The remaining slots stay zero.
        u,v=k+1,k*(k+1)
        a=np.asarray(g['node_raw'],np.float64)
        w=np.asarray(g['global_raw'],np.float64)
        require(np.max(abs(a[:,f]-norm['fixed_node']))<1.e-12 and
                np.max(abs(w[h]-norm['fixed_global']))<1.e-12,'Inputs outside fixed physics')
        # Apply z = (x - training_mean) / training_std to selected columns only. Use the same
        # fitted parameters for training, validation and test, including extrapolation to K=6.
        x['node'][t,:u]=(a[:,i]-mn)/sn
        x['global_features'][t]=(w[j]-mg)/sg
        x['node_mask'][t,:u]=True
        x['edge_mask'][t,:v]=True
        # The two edge attributes are binary SIC flags. Copy them without standardization.
        x['edge_index'][t,:,:v]=g['edge_index']
        x['edge_attr'][t,:v]=g['edge_attr']
        if targets is not None:
            y=physical_vector(targets[t],k)
            lim=x['physical_bounds'][t]
            # Check the first and last target entries against
            # the m_b and s intervals for this case.
            require((y[[0,-1]]>=lim[:,0]-1.e-14).all() and (y[[0,-1]]<=lim[:,1]+1.e-14).all(),
                    'T09 target violates scenario bounds')
            # The padded target is [m_b, m_1, ..., m_K,
            # padding, s]. Keep s in the last slot for all K.
            x['target'][t,:u],x['target'][t,-1]=y[:-1],y[-1]
    return tensor_batch(x)

def predict(rt, model, graphs, norm, *, silence=False):
    """Predict with fixed weights and optionally silence messages for the T12 comparison."""
    batch = pack(rt, graphs, norm)
    model.eval()
    handles = []
    try:
        if silence:
            if model.kind != "gnn":
                raise ValueError("Message control only applies to GNN")
            # Replace message outputs only during this forward pass. The node update still runs.
            for layer in model.layers:
                handles.append(layer.message.register_forward_hook(lambda m, i, out: torch.zeros_like(out)))
        with torch.inference_mode():
            out = model(**batch).numpy()
    finally:
        # Always remove the hooks so later inferences use the original network.
        for handle in handles:
            handle.remove()
    # Strip padded public slots to return one physical vector of length K+2 for each case.
    return rt.module("multik_graph").unpack_predictions(out, graphs)


