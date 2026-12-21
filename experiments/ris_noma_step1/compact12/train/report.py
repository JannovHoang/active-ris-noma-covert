"""Reload the T10 checkpoints and verify their losses before physical selection at T11."""
from math import ceil, isclose
from statistics import mean, stdev

import torch

from physics_data.v2.labels.protocol import fixed
from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded, signed, table, verified
from compact12.features import pack
from physics_update.v2.scenario import PROFILE
from physics_train.io import digest, tensor_identity
from .dataset import (BATCH, EPOCHS, KINDS, LAST, MODEL, OUT, PARAMS, RUNS, SEEDS,
                      run_name, supervised)
from .fit import check_history, make_model, record


def check_fit(plan, kind, seed):
    folder = OUT / 'runs' / run_name(kind, seed)
    path = folder / 'fit.json'
    require(path.resolve() == path, 'Unexpected link in training output')
    info = verified(path)
    # Count the final partial batch as a full optimizer update.
    steps = LAST * ceil(plan['counts']['train']['labeled'] / BATCH)
    require(info['run_sha256'] == plan['sha256'] and info['kind'] == kind and info['seed'] == seed
            and info['parameters'] == PARAMS[kind] and info['optimizer_steps'] == steps,
            f'Unexpected training record at {path}')
    best = check_history(info['history'], kind, seed, LAST)
    require(best == info['best_epoch'], 'Best validation epoch differs from history')
    slots = [(f'epoch_{e:03d}', e) for e in EPOCHS] + [('best', best)]
    for ref, (slot, epoch) in zip(info['checkpoints'], slots, strict=True):
        require((ref['slot'], ref['epoch'], ref['kind'], ref['seed']) == (slot, epoch, kind, seed)
                and ref['validation_weighted_loss'] == info['history'][epoch]['validation_weighted_loss'],
                'Checkpoint has inconsistent epoch or loss')
    # When best coincides with a milestone, both slots must contain identical tensors.
    if best in EPOCHS:
        require(info['checkpoints'][-1]['state_sha256'] ==
                info['checkpoints'][EPOCHS.index(best)]['state_sha256'], 'Two states for one epoch')
    return info


def load_checkpoint(rt, plan, ref):
    """Load the recorded weights and switch the model to evaluation mode."""
    kind, seed, slot = ref['kind'], ref['seed'], ref['slot']
    name = run_name(kind, seed)
    require(slot in {'best', *(f'epoch_{e:03d}' for e in EPOCHS)}
            and ref['path'] == f'runs/{name}/{slot}.pt', 'Unexpected checkpoint location')
    path = OUT / ref['path']
    require(path.resolve() == path and digest(path) == ref['file_sha256'], f'Changed file: {path}')
    # Verify the file digest before loading. Compare the tensor digest separately below.
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved.pop('state_dict')
    expected = {key: value for key, value in ref.items() if key not in ('path', 'file_sha256')}
    expected.update(profile=PROFILE, format='ris_noma_12_weights_v1', run_sha256=plan['sha256'],
                    model_config=MODEL, normalizer_sha256=plan['normalizer_sha256'])
    require(saved == expected and tensor_identity(state) == ref['state_sha256'],
            f'Inconsistent weights: {path}')
    model = make_model(rt, kind, seed)
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def check_output(model, batch):
    # Check the power shares and padded slots here. T11 evaluates DEP, QoS and outage.
    v = model(**batch)
    bounds, mask = batch['physical_bounds'], batch['node_mask']
    # The Alice shares must sum to one. The final entry s is a separate RIS power fraction.
    shares = v[:, :-1]
    pair = v[:, [0, -1]]
    require(shares.shape == mask.shape and bool(torch.isfinite(v).all())
            and bool((shares >= 0).all()) and bool((shares[~mask] == 0).all())
            and bool((torch.abs(shares.sum(-1)-1) <= 1.e-12).all())
            and bool((pair >= bounds[:, :, 0]-1.e-12).all())
            and bool((pair <= bounds[:, :, 1]+1.e-12).all()), 'Invalid model allocation')


def aggregate(runs):
    """Compute the mean and sample standard deviation across training seeds at each epoch."""
    curve = []
    for kind in KINDS:
        for epoch in range(LAST+1):
            row = dict(kind=kind, epoch=epoch, seeds=len(SEEDS))
            for split in ('train', 'validation'):
                vals = [runs[kind, seed][epoch][split+'_weighted_loss'] for seed in SEEDS]
                row[split+'_mean'], row[split+'_sd'] = mean(vals), stdev(vals)
            curve.append(row)
    return curve


def make_report(rt, plan, norm, rows, read_only):
    train = supervised(rt, rows['train'], norm)
    valid = supervised(rt, rows['validation'], norm)
    # All 512 inputs can be checked for valid output shapes, even without a PSO target.
    all_valid = pack(rt, [r['graph'] for r in rows['validation']], norm)
    curves, runs, refs, history = {}, [], [], []
    for kind, seed in RUNS:
        info = check_fit(plan, kind, seed)
        start = tensor_identity(make_model(rt, kind, seed).state_dict())
        require(start == info['start_sha256'], 'Initialization differs from requested seed')
        curves[kind, seed] = info['history']
        history.extend(info['history'])
        # Recompute each checkpoint's losses with its saved weights on the original labeled rows.
        for ref in info['checkpoints']:
            model = load_checkpoint(rt, plan, ref)
            e = ref['epoch']
            row = record(model, kind, seed, e, train, valid)
            for field in ('train_weighted_loss', 'validation_weighted_loss'):
                require(isclose(row[field], info['history'][e][field], rel_tol=1.e-7, abs_tol=1.e-13),
                        f"Loss mismatch at {ref['path']}")
            check_output(model, all_valid)
            refs.append(ref)
        runs.append({k: v for k, v in info.items() if k not in ('history', 'checkpoints')})
        print(f"T10 {kind.upper()} seed {seed}: best epoch {info['best_epoch']}, "
              f"validation loss {info['checkpoints'][-1]['validation_weighted_loss']:.9g}", flush=True)
    curve = aggregate(curves)
    require(len(history) == 1206 and len(refs) == len(set(r['path'] for r in refs)) == 36
            and len(curve) == 402, 'Incomplete training report')
    # Six runs each have 201 records including initialization. T11 receives 36 checkpoint slots.
    result = signed(dict(stage='T10', profile=PROFILE, plan_sha256=plan['sha256'],
        normalizer_sha256=plan['normalizer_sha256'], selection_sha256=plan['selection_sha256'],
        counts=plan['counts'], runs=runs, history_rows=len(history), checkpoints=refs,
        optimizer_steps=sum(r['optimizer_steps'] for r in runs),
        validation_graphs_checked=len(rows['validation']), test_used=False,
        used_audit_for_filtering=False, selection_by_physics=False, loss_sd_ddof=1))
    fixed(OUT / 'report', {'summary.json': encoded(result), 'history.csv': table(history),
          'checkpoints.csv': table(refs), 'loss_by_epoch.csv': table(curve)}, read_only)
    return result, curve
