"""Search-only inputs -> global proposal freeze -> independent final audit."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from multiprocessing import get_context
from pathlib import Path
import gc
import time
from physics_data.design import cases, root_seed
from physics_select.physics import CachedAssessment, context, pso_run
from physics_update.evaluator import AllocationEvaluator
from physics_update.graph import statistical_graph
from .design import preflight
from .io import cached, identity, immutable, load, save
from .predict import check_prediction, models_for, predict_one


def search_group(runtime, manifest, job, output, models):
    sig, p = manifest["manifest_sha256"], manifest["plan"]
    path = Path(output) / "search" / (job["id"] + ".json")
    previous = cached(path, sig)
    if previous is not None:
        return True
    c, layout, bank, info = context(runtime, job, p, "search")
    order = runtime.module("channels").public_order(bank).astype(int).tolist()
    records = []
    warmup_seconds = 0.
    for i, case in enumerate(cases(p, root_seed(runtime), job["layout_id"])):
        cc = deepcopy(c); cc["total_dbm"] = case["power_dbm"]
        sid = f"{job['id']}_c{case['case_index']:02d}"
        t = time.perf_counter()
        graph = statistical_graph(runtime, cc, layout, bank, order, case["xi"], manifest["profile"])
        graph_seconds = time.perf_counter() - t
        row = {"scenario_id": sid, "split": job["split"], "layout_id": job["layout_id"],
               "n_public": job["n_public"], "power_dbm": case["power_dbm"], "xi": case["xi"], "graph": graph}
        if i == 0:
            t = time.perf_counter()
            for kind in ("gnn", "mlp"):
                predict_one(runtime, models[kind], row, manifest["normalizer"], manifest["protocol"]["selected_models"][kind]["delta"])
            warmup_seconds += time.perf_counter() - t
        allocations, neural = [], {}
        for kind in ("gnn", "mlp"):
            t = time.perf_counter()
            a = predict_one(runtime, models[kind], row, manifest["normalizer"], manifest["protocol"]["selected_models"][kind]["delta"])
            elapsed = time.perf_counter() - t
            check_prediction(cc, layout, a, manifest["profile"])
            neural[kind] = (a, elapsed)
            allocations.append({"id": f"{sid}_{kind}_direct", "method": kind + "_direct", "pso_seed": None,
                "budget": 0, "allocation_original_id": a, "inference_seconds": elapsed,
                "feature_seconds": graph_seconds, "allocation_seconds": elapsed + graph_seconds})
        objective = AllocationEvaluator(runtime, cc, layout, bank, order, manifest["profile"], search=True)
        for seed in p["pso_seeds"]:
            for method in ("full_pso", "random_short_pso", "gnn_short_pso", "mlp_short_pso"):
                kind = method[:3] if method.startswith(("gnn_", "mlp_")) else None
                warm = neural[kind][0] if kind else None
                budget = p["full_budget"] if method == "full_pso" else p["short_budget"]
                t = time.perf_counter()
                value = pso_run(runtime, objective, row, job, p, method, seed, budget, warm)
                pso_seconds = time.perf_counter() - t
                nn_seconds = neural[kind][1] if kind else 0.
                feature = graph_seconds if kind else 0.
                value.update(inference_seconds=nn_seconds, feature_seconds=feature,
                             pso_call_seconds=pso_seconds, allocation_seconds=pso_seconds + nn_seconds + feature)
                allocations.append(value)
        records.append({**row, "graph_sha256": identity(graph), "feature_seconds": graph_seconds, "rows": allocations})
    save(path, {"manifest_sha256": sig, "job": job, "bank": info, "order": order,
                "physical_config": c, "neural_warmup_calls": 2, "neural_warmup_seconds": warmup_seconds,
                "protocol_sha256": manifest["protocol"]["protocol_sha256"], "cases": records})
    del bank, objective
    gc.collect()
    return False


def freeze_searches(manifest, output):
    sig, root = manifest["manifest_sha256"], Path(output)
    hashes = {j["id"]: identity(load(root / "search" / (j["id"] + ".json"), sig)) for j in manifest["groups"]}
    value = {"manifest_sha256": sig, "protocol_sha256": manifest["protocol"]["protocol_sha256"],
             "groups": hashes, "search_freeze_sha256": identity(hashes)}
    immutable(root / "search_freeze.json", value, sig)
    return value


def frozen_search(manifest, output, job):
    sig, root = manifest["manifest_sha256"], Path(output)
    frozen = load(root / "search_freeze.json", sig)
    if frozen["protocol_sha256"] != manifest["protocol"]["protocol_sha256"] or frozen["search_freeze_sha256"] != identity(frozen["groups"]):
        raise ValueError("Final proposal freeze differs from the selected protocol")
    value = load(root / "search" / (job["id"] + ".json"), sig)
    if identity(value) != frozen["groups"][job["id"]]:
        raise ValueError("Search proposals changed after freeze")
    return frozen, value


def audit_group(runtime, manifest, job, output):
    sig, p = manifest["manifest_sha256"], manifest["plan"]
    frozen, source = frozen_search(manifest, output, job)
    path = Path(output) / "audit" / (job["id"] + ".json")
    previous = cached(path, sig)
    if previous is not None:
        if previous["search_freeze_sha256"] != frozen["search_freeze_sha256"]:
            raise ValueError("Audit cache uses another proposal freeze")
        return True
    c, layout, bank, info = context(runtime, job, p, "audit")
    # Thu tu SIC va allocations chi lay tu search, khong sap lai theo audit.
    scorer = CachedAssessment(runtime, c, layout, bank, source["order"], manifest["profile"])
    rows = []
    for case in source["cases"]:
        for proposal in case["rows"]:
            meta = {k: proposal[k] for k in ("id", "method", "pso_seed", "budget", "allocation_seconds")}
            rows.append({"scenario_id": case["scenario_id"], **meta,
                         **scorer.assess(case, proposal["allocation_original_id"], manifest["counts"]["audit_family_size"],
                                        manifest["counts"]["alpha_per_group"])})
    save(path, {"manifest_sha256": sig, "job": job, "bank": info,
                "protocol_sha256": manifest["protocol"]["protocol_sha256"],
                "search_freeze_sha256": frozen["search_freeze_sha256"], "rows": rows})
    del bank, scorer
    gc.collect()
    return False


_RUNTIME = _MODELS = None


def initialize_worker(repo, mode, signature, role):
    global _RUNTIME, _MODELS
    runtime, manifest, inputs, _ = preflight(repo, mode)
    if manifest["manifest_sha256"] != signature:
        raise ValueError("Worker input/source/environment differs from coordinator")
    _RUNTIME = runtime
    _MODELS = models_for(runtime, manifest, inputs) if role == "search" else None


def worker_task(role, manifest, job, output):
    return (search_group(_RUNTIME, manifest, job, output, _MODELS) if role == "search"
            else audit_group(_RUNTIME, manifest, job, output))


def run_phase(runtime, manifest, inputs, output, role, workers, notify=print):
    tasks = manifest["groups"]
    reused = 0
    if workers == 1:
        models = models_for(runtime, manifest, inputs) if role == "search" else None
        for i, job in enumerate(tasks, 1):
            old = search_group(runtime, manifest, job, output, models) if role == "search" else audit_group(runtime, manifest, job, output)
            reused += int(old)
            notify(f"{role.capitalize()} {i}/{len(tasks)}: {job['id']} ({'cache' if old else 'new'})", flush=True)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=initialize_worker,
                                   initargs=(str(runtime.repo), manifest["plan"]["mode"], manifest["manifest_sha256"], role))
        futures = {pool.submit(worker_task, role, manifest, job, str(output)): job for job in tasks}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                old = future.result(); reused += int(old)
                notify(f"{role.capitalize()} {i}/{len(tasks)}: {futures[future]['id']} ({'cache' if old else 'new'})", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    return reused
