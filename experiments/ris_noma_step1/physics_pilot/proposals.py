"""Archived prediction, declared projection, and paired normalized PSO starts."""
from copy import deepcopy
import hashlib
import time
import numpy as np
import torch
from physics_update.allocations import physical_vector, encode, decode
from physics_update.radio import allocation_domain


def entropy(c, job, plan, stream, seed=0):
    return [int(c["root_seed"]), int(job["layout_id"]), int(job["n_public"]), int(plan["streams"][stream]), int(seed)]


def rng(fields):
    return np.random.default_rng(np.random.SeedSequence(fields))


def array_hash(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def projected(canonical, domain, delta, legacy_mb_lower):
    a = physical_vector(canonical, len(canonical) - 2)
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("Invalid declared legacy calibration")
    calibrated = a.copy()
    calibrated[0] = max(float(legacy_mb_lower), float(a[0] - delta))
    calibrated[1:-1] *= (1 - calibrated[0]) / (1 - a[0])
    updated = calibrated.copy()
    domain.require_nonempty()
    updated[0] = np.clip(calibrated[0], domain.mb.lower, domain.mb.upper)
    updated[-1] = np.clip(calibrated[-1], domain.s.lower, domain.s.upper)
    # Chi chia lai public theo ty le cu; khong sua ket qua sau selection/audit.
    updated[1:-1] *= (1 - updated[0]) / (1 - calibrated[0])
    physical_vector(updated, len(a) - 2)
    return calibrated, updated


class ArchivedModels:
    def __init__(self, runtime, pairs):
        from .storage import read
        self.runtime = runtime
        self.index = read(runtime.development / "models.json")
        self.models = {}
        torch.set_num_threads(1)
        for pair in pairs:
            for kind in ("gnn", "mlp"):
                key = f"{kind}_s{pair['model_seed']}"
                ref = self.index[key]
                model, saved = runtime.module("curve_models").load_model(runtime.development / ref["path"])
                if saved["seed"] != pair["model_seed"] or saved["physical_gradient"]:
                    raise ValueError("Unexpected archived training metadata")
                self.models[key] = (model, saved, ref)

    def predict(self, kind, seed, c, layout, bank, order, xi, profile):
        key = f"{kind}_s{seed}"
        model, saved, ref = self.models[key]
        # Mang cu nhan bounds/normalizer CU dung nhu luc train; projection la buoc rieng.
        graph = self.runtime.module("multik_graph").statistical_graph(c, layout, bank, order, xi)
        start = time.perf_counter()
        with torch.inference_mode():
            raw = self.runtime.module("multik_models").predict(model, [graph], saved["normalization"])[0]
        forward_seconds = time.perf_counter() - start
        canonical = self.runtime.module("multik_core").physical_allocation(raw, c["n_public"], c["bounds"])
        calibrated, new = projected(canonical, allocation_domain(c, layout, profile), ref["delta"], c["bounds"]["mb"][0])
        return {"raw_float32_prediction": raw.tolist(), "canonical_prediction": canonical.tolist(),
                "unprojected_calibrated": calibrated.tolist(), "projected_allocation": new.tolist(),
                "legacy_delta": ref["delta"], "selected_epoch": saved["epoch"], "model_path": ref["path"],
                "model_sha256": ref["sha256"], "normalizer_refit": False,
                "projection_max_abs_change": float(np.max(np.abs(new - calibrated))),
                "mb_clipped": bool(new[0] != calibrated[0]), "s_clipped": bool(new[-1] != calibrated[-1]),
                "forward_and_pack_seconds": forward_seconds}


def run_pso(runtime, objective, xi, budget, plan, c, job, pso_seed, warm=None):
    module = runtime.module("pso")
    inherited = deepcopy(runtime.plan["pso_settings"])
    inherited["sweeps"] = budget // inherited["swarm_size"]
    settings = module.PSOSettings(**inherited)
    fields = entropy(c, job, plan, "pso", pso_seed)
    starts = rng(entropy(c, job, plan, "initial", pso_seed)).uniform(size=(settings.swarm_size, objective.k + 1))
    base_hash = array_hash(starts)
    if warm is not None:
        starts[0] = encode(warm, objective.order, objective.domain)
    start_hash = array_hash(starts)
    counters = {"evaluations": 0, "rf_violations": 0, "domain_violations": 0}

    def observed(z):
        out = objective.evaluate(z, xi)
        counters["evaluations"] += 1
        counters["rf_violations"] += int(not all(out.metrics["rf_checks"].values()))
        counters["domain_violations"] += int(not all(out.metrics["domain_checks"].values()))
        return out

    started = time.perf_counter()
    # RNG giong nhau giu ca initial velocity va r1/r2; budget khac thi lich inertia khac.
    result = module.optimize(observed, objective.k + 1, settings, rng(fields), initial_positions=starts)
    seconds = time.perf_counter() - started
    if result.evaluations != budget or counters["evaluations"] != budget:
        raise ArithmeticError("PSO budget accounting mismatch")
    if counters["rf_violations"] or counters["domain_violations"]:
        raise ArithmeticError("A bounded PSO proposal violated its RF/domain")
    y = decode(result.position, objective.order, objective.domain)
    return y, {"objective_evaluations": result.evaluations, "feasible_evaluations": result.feasible_evaluations,
               "search_feasible": result.outcome.feasible, "search_violation": result.outcome.violation,
               "search_bob_rate": result.outcome.score, "search_dep_gamma": result.outcome.metrics["dep_min"],
               "position": result.position.tolist(), "history": result.history,
               "pso_entropy": fields, "base_initial_swarm_sha256": base_hash,
               "actual_initial_swarm_sha256": start_hash, "warm_start_used": warm is not None,
               "bounded_evaluation_counters": counters, "pso_seconds_with_observer": seconds}
