"""Fit the allocation regressors and save both recovery state and T11 candidate weights."""
from copy import deepcopy
from functools import lru_cache
from math import ceil, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from physics_data.v2.layouts import require
from physics_data.v2.storage import encoded, signed
from compact12.model import AllocationNetwork, allocation_loss
from physics_update.v2.scenario import PROFILE
from physics_train.io import commit_progress, digest, load_progress, tensor_identity
from .dataset import (ADAM, BATCH, CLIP, EPOCHS, LAST, MODEL, OUT, PARAMS, read_data, run_name,
                      supervised)


def cpu():
    # Each worker trains one model on one CPU thread. Keep the Torch operations deterministic.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def make_model(rt, kind, seed):
    cpu()
    # Reset the seed immediately before initialization so worker scheduling cannot change weights.
    torch.manual_seed(seed)
    model = AllocationNetwork(rt, kind, **MODEL)
    require(sum(p.numel() for p in model.parameters()) == PARAMS[kind], 'Unexpected network size')
    return model


@torch.inference_mode()
# Record full-split losses without accumulating gradients or updating the model.
def record(model, kind, seed, epoch, train, valid):
    model.eval()

    def evaluate(pair):
        x, target = pair
        loss = float(allocation_loss(model(**x), target, x['node_mask']))
        require(isfinite(loss) and loss >= 0., 'Nonfinite evaluation loss')
        return loss
    return dict(kind=kind, seed=seed, epoch=epoch, train_weighted_loss=evaluate(train),
                validation_weighted_loss=evaluate(valid))


def check_history(history, kind, seed, last):
    require(len(history) == last+1 and all(r['kind'] == kind and r['seed'] == seed
            and r['epoch'] == i and all(isfinite(r[k]) and r[k] >= 0
            for k in ('train_weighted_loss', 'validation_weighted_loss'))
            for i, r in enumerate(history)), 'Incomplete history or wrong run')
    # Epoch zero describes the initial network. Only epochs 1 through
    # last can win. Python's min keeps the earlier epoch when losses tie.
    return min(range(1, last+1), key=lambda e:history[e]['validation_weighted_loss']) if last else None


def publish_fit(name, meta, history, saved, best_epoch, start_hash):
    kind, seed, plan = meta
    folder = OUT / 'runs' / name
    require(folder.resolve() == folder and not folder.exists(), f'Unexpected output {folder}')
    folder.parent.mkdir(parents=True, exist_ok=True)
    signature = plan['sha256']
    refs = []
    # Keep the best slot even when it shares an epoch and weights with a scheduled checkpoint.
    slots = [(f'epoch_{e:03d}',e,saved[e]) for e in EPOCHS] + [('best',best_epoch,saved['best'])]
    with TemporaryDirectory(dir=folder.parent, prefix='.writing_') as tmp:
        ready = Path(tmp) / 'ready'
        ready.mkdir()
        for tag, epoch, weights in slots:
            file = ready / (tag + '.pt')
            # The tensor digest identifies the weights. The
            # file digest below also covers the metadata.
            ref = dict(kind=kind, seed=seed, slot=tag, epoch=epoch, state_sha256=tensor_identity(weights),
                       validation_weighted_loss=history[epoch]['validation_weighted_loss'])
            payload = dict(**ref, profile=PROFILE, format='ris_noma_12_weights_v1',
                           run_sha256=signature, model_config=MODEL,
                           normalizer_sha256=plan['normalizer_sha256'], state_dict=weights)
            torch.save(payload, file)
            refs.append(dict(**ref, path=f'runs/{name}/{file.name}', file_sha256=digest(file)))
        # The final batch can be smaller than 32. With 2,046 labels there are 64 updates per epoch.
        steps = LAST*ceil(plan['counts']['train']['labeled']/BATCH)
        info = signed(dict(profile=PROFILE, run_sha256=signature, kind=kind, seed=seed,
                           start_sha256=start_hash, best_epoch=best_epoch, parameters=PARAMS[kind],
                           optimizer_steps=steps, history=history, checkpoints=refs))
        (ready / 'fit.json').write_text(encoded(info), encoding='utf-8', newline='\n')
        # Publish the run only after the weights and their index have all been written.
        ready.rename(folder)


@lru_cache(maxsize=1)
def worker_inputs():
    cpu()
    rt, plan, norm, rows = read_data()
    return (rt, plan, supervised(rt, rows['train'], norm), supervised(rt, rows['validation'], norm))


def train_run(kind, seed, signature):
    name = run_name(kind, seed)
    rt, plan, train, valid = worker_inputs()
    require(plan['sha256'] == signature, 'Training data or recipe changed since launch')
    x, y = train
    model = make_model(rt, kind, seed)
    start_hash = tensor_identity(model.state_dict())
    # Adam keeps moving averages of gradients and squared gradients for each parameter.
    # ADAM in dataset.py supplies the learning rate, weight decay, betas and epsilon.
    adam = torch.optim.Adam(model.parameters(), **{**ADAM, 'betas': tuple(ADAM['betas'])})
    # NumPy controls the order of training examples independently of Torch initialization.
    rng = np.random.default_rng(seed)
    progress = OUT / 'progress' / name
    require(progress.resolve() == progress, 'Redirected progress directory')
    progress.mkdir(parents=True, exist_ok=True)
    state = load_progress(progress, signature)
    if state is None:
        epoch, best_epoch, saved = 0, None, {}
        history = [record(model, kind, seed, 0, train, valid)]
    else:
        epoch, history = state['epoch'], state['history']
        require(state['name'] == name and state['initial'] == start_hash
                and 0 < epoch <= LAST and epoch % 10 == 0, 'Incompatible training state')
        best_epoch = check_history(history, kind, seed, epoch)
        saved = state['saved']
        require(best_epoch == state['best_epoch'] and
                set(saved) == {'best', *(e for e in EPOCHS if e<=epoch)}, 'Missing snapshot')
        # Restore weights, Adam moments and both random generators before taking the next step.
        model.load_state_dict(state['model'], strict=True)
        adam.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        require(record(model,kind,seed,epoch,train,valid) == history[-1], 'Resume loss changed')
    print(f'T10 {name}: starting at epoch {epoch}/{LAST}', flush=True)
    for epoch in range(epoch+1, LAST+1):
        model.train()
        # Draw one permutation per epoch so every selected label is used once in that epoch.
        permutation = rng.permutation(len(y))
        for offset in range(0, len(y), BATCH):
            idx = permutation[offset:offset+BATCH]
            # Index every tensor with the same rows to preserve graph, bounds and target alignment.
            batch = {key: tensor[idx] for key, tensor in x.items()}
            # Clear gradients left by the previous mini-batch. PyTorch accumulates them by default.
            adam.zero_grad(set_to_none=True)
            # allocation_loss in physics_update/models.py compares predictions with
            # T09 targets. Per case, the loss is (32*e_b^2 + 2*mean_i(e_i^2) +
            # e_s^2) / 35, where each e is prediction minus target. The public mean
            # skips padding and gives that group the same total weight for every K.
            # Average these losses over the batch. DEP is assessed at T11.
            loss = allocation_loss(model(**batch), y[idx], batch['node_mask'])
            if not torch.isfinite(loss):
                raise ArithmeticError('Nonfinite training loss')
            # Backpropagate through the power decoder and encoders to obtain parameter gradients.
            loss.backward()
            # Limit the total gradient norm to CLIP before the optimizer reads it.
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            # Adam updates the weights once per mini-batch. Validation below never updates weights.
            adam.step()
        item = record(model, kind, seed, epoch, train, valid)
        history.append(item)
        val = item['validation_weighted_loss']
        # Copy the parameter values so further training cannot alter an earlier checkpoint.
        if epoch in EPOCHS:
            saved[epoch] = deepcopy(model.state_dict())
        # Strict improvement keeps the first minimum. Training still continues to epoch 200.
        if best_epoch is None or val < history[best_epoch]['validation_weighted_loss']:
            best_epoch = epoch
            saved['best'] = deepcopy(model.state_dict())
        if epoch % 10 == 0:
            # Save the model, Adam state and both random
            # generators every ten epochs for exact recovery.
            commit_progress(progress, dict(run_manifest_sha256=signature, name=name, epoch=epoch,
                model=model.state_dict(), optimizer=adam.state_dict(), initial=start_hash,
                numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                history=history, saved=saved, best_epoch=best_epoch))
            if epoch % 20 == 0 or epoch in EPOCHS:
                print(f'T10 {name}: epoch {epoch}/{LAST}  val loss={val:.8g}', flush=True)
    require(best_epoch == check_history(history,kind,seed,LAST), 'Invalid best epoch')
    publish_fit(name,(kind,seed,plan),history,saved,best_epoch,start_hash)
    print(f'T10 {name}: saved 6 checkpoints, best epoch {best_epoch}', flush=True)
    return name
