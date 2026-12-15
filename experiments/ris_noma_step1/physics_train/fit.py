"""CPU Adam regression, fixed snapshots and exact epoch-boundary resume."""
from copy import deepcopy
import math
from pathlib import Path
import time
import numpy as np
import torch
from physics_update.models import AllocationNetwork, allocation_loss, checkpoint_metadata
from .data import packed, supervised
from .io import checked, commit_progress, digest, frozen, load_progress, save, tensor_identity, torch_save


def subset(data, indices):
    part = {k: v[indices] for k, v in data.items()}
    return part, part.pop("target", None)


def errors(prediction, target, mask):
    k = mask[:, 1:].sum(-1)
    e2 = (prediction - target).square()
    weighted = (32 * e2[:, 0] + 2 * (e2[:, 1:-1] * mask[:, 1:]).sum(-1) / k + e2[:, -1]) / 35
    mse = (e2[:, 0] + (e2[:, 1:-1] * mask[:, 1:]).sum(-1) + e2[:, -1]) / (k + 2)
    return {"weighted_loss": float(weighted.mean()), "mse": float(mse.mean())}


def evaluate(model, data, batch_size):
    model.eval()
    n = len(data["node"])
    total = {"weighted_loss": 0., "mse": 0.}
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch, target = subset(data, slice(start, end))
            result = errors(model(**batch), target, batch["node_mask"])
            for key in total:
                total[key] += result[key] * (end - start) / n
    if not all(np.isfinite(v) and v >= 0 for v in total.values()):
        raise ArithmeticError("Nonfinite regression metric")
    return total


def make_model(runtime, kind, plan, seed):
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    return AllocationNetwork(runtime, kind, plan["hidden"], plan["layers"], plan["mlp_inner"])


def model_checkpoint(model, state, kind, seed, epoch, manifest, validation):
    meta = checkpoint_metadata(model, manifest["normalizer"]["physics_profile_sha256"],
                               manifest["normalizer"], label_schema="physics_update_v1")
    return {**meta, "producer": "physics_train_v1", "run_manifest_sha256": manifest["run_manifest_sha256"],
            "dataset_sha256": manifest["dataset"]["dataset_sha256"], "seed": seed, "epoch": epoch,
            "validation_errors": validation, "state_dict": state, "state_sha256": tensor_identity(state),
            "training_config": manifest["plan"], "training_layout_ids": manifest.get("training_layout_ids", []),
            "physical_selection_performed": False, "test_used_for_training_or_selection": False,
            "output_delta": 0.}


def train_fit(runtime, manifest, data, output, kind, seed, stop_after_epoch=None, log=print):
    folder = Path(output) / "fits" / f"{kind}_s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    signature, plan = manifest["run_manifest_sha256"], manifest["plan"]
    model = make_model(runtime, kind, plan, seed)
    initial_sha = tensor_identity(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=plan["learning_rate"], weight_decay=plan["weight_decay"],
                                 betas=tuple(plan["adam_betas"]), eps=plan["adam_epsilon"], decoupled_weight_decay=False)
    random = np.random.default_rng(seed)
    train_rows, val_rows = (supervised(data["views"][s]) for s in ("train", "validation"))
    training = packed(runtime, train_rows, data["normalizer"], True)
    validation = packed(runtime, val_rows, data["normalizer"], True)
    state = load_progress(folder, signature)
    best_state, best_epoch, best_errors = None, None, None
    snapshots, history, start_epoch, seconds_before = {}, [], 0, 0.
    if state is not None:
        if state["kind"] != kind or state["seed"] != seed or state["initial_state_sha256"] != initial_sha:
            raise ValueError("Resume model/seed/initialization differs")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        random.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        best_state, best_epoch, best_errors = state["best_state"], state["best_epoch"], state["best_errors"]
        snapshots, history, start_epoch = state["snapshots"], state["history"], state["epoch"]
        seconds_before = state["training_seconds"]
        if [r["epoch"] for r in history] != list(range(start_epoch + 1)):
            raise ValueError("Resume history contains missing or duplicate epochs")
        if start_epoch > plan["epochs"]:
            raise ValueError("Resume exceeds the declared budget")
        log(f"Resume {kind} seed={seed}: epoch {start_epoch}/{plan['epochs']}", flush=True)
    else:
        tr, va = evaluate(model, training, plan["evaluation_batch_size"]), evaluate(model, validation, plan["evaluation_batch_size"])
        history = [{"epoch": 0, "train": tr, "validation": va}]
    started = time.perf_counter()
    steps_this_call = 0

    def progress(epoch):
        commit_progress(folder, {"format": "physics_train_optimizer_v1", "run_manifest_sha256": signature,
            "kind": kind, "seed": seed, "epoch": epoch, "initial_state_sha256": initial_sha,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "numpy_rng": random.bit_generator.state,
            "torch_rng": torch.get_rng_state(), "best_state": best_state, "best_epoch": best_epoch,
            "best_errors": best_errors, "history": history, "snapshots": snapshots,
            "training_seconds": seconds_before + time.perf_counter() - started})

    if state is None:
        progress(0)
    for epoch in range(start_epoch + 1, plan["epochs"] + 1):
        model.train()
        indices = random.permutation(len(train_rows))
        for start in range(0, len(indices), plan["batch_size"]):
            batch, target = subset(training, indices[start:start + plan["batch_size"]])
            optimizer.zero_grad(set_to_none=True)
            # Chi gradient hoi quy nhan PSO; khong goi DEP/QoS/outage trong loss.
            loss = allocation_loss(model(**batch), target, batch["node_mask"])
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            steps_this_call += 1
        tr = evaluate(model, training, plan["evaluation_batch_size"])
        va = evaluate(model, validation, plan["evaluation_batch_size"])
        history.append({"epoch": epoch, "train": tr, "validation": va})
        # Bang nhau thi giu epoch som hon; validation khong tham gia backward.
        if best_errors is None or va["weighted_loss"] < best_errors["weighted_loss"]:
            best_state, best_epoch, best_errors = deepcopy(model.state_dict()), epoch, va
        if epoch in plan["snapshot_epochs"]:
            snapshots[str(epoch)] = {"state": deepcopy(model.state_dict()), "validation": va}
        progress(epoch)
        if epoch == 1 or epoch % 20 == 0 or epoch == plan["epochs"]:
            log(f"{kind.upper()} seed={seed} epoch {epoch}/{plan['epochs']}: train={tr['weighted_loss']:.7g}, validation={va['weighted_loss']:.7g}", flush=True)
        if epoch == stop_after_epoch:
            raise InterruptedError("Synthetic interruption after an atomic epoch checkpoint")
    state = load_progress(folder, signature)
    if state["epoch"] != plan["epochs"] or best_state is None:
        raise ValueError("Incomplete fit")
    refs = {}
    candidates = [(f"epoch_{e:03d}", e, snapshots[str(e)]["state"], snapshots[str(e)]["validation"]) for e in plan["snapshot_epochs"]]
    candidates.append(("best", best_epoch, best_state, best_errors))
    for name, epoch, weights, va in candidates:
        path = folder / (name + ".pt")
        checkpoint = model_checkpoint(model, weights, kind, seed, epoch, manifest, va)
        if path.exists() and (path.with_name(path.name + ".sha256").exists() or (folder / "fit.json").exists()):
            from .io import torch_load
            previous = torch_load(path)
            if (previous["state_sha256"] != checkpoint["state_sha256"] or previous["run_manifest_sha256"] != signature
                    or previous["epoch"] != epoch or previous["validation_errors"] != va):
                raise ValueError("A frozen checkpoint changed")
        else:
            torch_save(path, checkpoint)
        refs[name] = {"path": path.relative_to(output).as_posix(), "sha256": digest(path), "epoch": epoch,
                      "state_sha256": checkpoint["state_sha256"], "validation_errors": va}
    frozen(folder / "history.json", {"run_manifest_sha256": signature, "rows": history})
    info = {"run_manifest_sha256": signature, "completed": True, "kind": kind, "seed": seed,
            "parameters": sum(p.numel() for p in model.parameters()), "epochs_completed": plan["epochs"],
            "optimizer_steps": plan["epochs"] * math.ceil(len(train_rows) / plan["batch_size"]),
            "initial_state_sha256": initial_sha, "final_state_sha256": tensor_identity(model.state_dict()),
            "best_epoch": best_epoch, "best_validation_errors": best_errors, "candidates": refs,
            "training_seconds": state["training_seconds"], "physical_gradient": False,
            "physical_selection_performed": False, "final_test_used": False}
    frozen(folder / "fit.json", info)
    return info, steps_this_call
