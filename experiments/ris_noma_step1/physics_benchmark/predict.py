"""Inference on unlabeled variable-K graphs with the frozen train normalizer."""
import numpy as np
import torch
from physics_train.data import packed
from physics_train.predict import load_model
from physics_select.proposals import calibrated
from physics_update.allocations import domain_checks
from physics_update.radio import allocation_domain, RadioState, rf_report


def models_for(runtime, manifest, inputs):
    return {kind: load_model(runtime, inputs["training"] / ref["path"], inputs["training_manifest"])[0]
            for kind, ref in manifest["protocol"]["selected_models"].items()}


def predict_one(runtime, model, row, normalizer, delta):
    batch = packed(runtime, [row], normalizer)
    with torch.inference_mode():
        raw = model(**batch).cpu().numpy()[0]
    k = row["n_public"]
    if not np.all(raw[k + 1:-1] == 0):
        raise ArithmeticError("Padding received power")
    # Dau ra la thu tu user goc; khong sap lai theo hang SIC lan nua.
    allocation = calibrated(np.r_[raw[:k + 1], raw[-1]], delta, row["graph"]["physical_bounds"])
    if len(allocation) != k + 2 or not np.isfinite(allocation).all():
        raise ArithmeticError("Invalid neural output shape or values")
    return allocation


def check_prediction(c, layout, allocation, profile):
    domain = allocation_domain(c, layout, profile).require_nonempty()
    _, rf = rf_report(RadioState.from_config(c, layout), allocation[-1], profile)
    flags = {**domain_checks(allocation, domain), **rf}
    if not all(flags.values()):
        raise ArithmeticError("Neural output violates RF/domain/simplex")
    return flags
