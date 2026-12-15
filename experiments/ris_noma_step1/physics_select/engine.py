"""Freeze -> model selection -> PSO search -> budget selection -> audit."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from copy import deepcopy
import gc
from physics_update.evaluator import AllocationEvaluator
from .analysis import require_models, require_protocol
from .design import groups, preflight, role_alpha, role_family
from .io import cached, identity, immutable, load, save
from .physics import CachedAssessment, context, pso_run
from .proposals import proposal_group, require_proposals


def selection_group(runtime, manifest, job, output):
    sig = manifest["manifest_sha256"]
    frozen = require_proposals(output, sig)
    path = Path(output) / "selection" / (job["id"] + ".json")
    old = cached(path, sig)
    if old is not None:
        if old["proposals_sha256"] != frozen["proposals_sha256"]:
            raise ValueError("Model-selection cache freeze mismatch")
        return True
    source = proposal_group(output, sig, job["id"])
    c, layout, bank, info = context(runtime, job, manifest["plan"], "selection")
    scorer = CachedAssessment(runtime, c, layout, bank, source["order"], manifest["profile"])
    cases = []
    for row in source["cases"]:
        values = [{"scenario_id": row["scenario_id"], "variant_id": vid,
                   **scorer.assess(row, a, role_family(manifest, "selection"), role_alpha(manifest, "selection"))}
                  for vid, a in row["allocations"].items()]
        cases.append({"scenario_id": row["scenario_id"], "rows": values})
    save(path, {"manifest_sha256": sig, "job": job, "bank": info,
                "proposals_sha256": frozen["proposals_sha256"], "cases": cases})
    del bank, scorer
    gc.collect()
    return False


def search_group(runtime, manifest, job, output):
    sig, plan = manifest["manifest_sha256"], manifest["plan"]
    choice = require_models(manifest, output)
    path = Path(output) / "search" / (job["id"] + ".json")
    old = cached(path, sig)
    if old is not None:
        if old["choices_sha256"] != choice["choices_sha256"]:
            raise ValueError("PSO cache uses another model selection")
        return True
    source = proposal_group(output, sig, job["id"])
    c, layout, bank, info = context(runtime, job, plan, "search")
    cases = []
    for row in source["cases"]:
        cc = deepcopy(c); cc["total_dbm"] = row["power_dbm"]
        objective = AllocationEvaluator(runtime, cc, layout, bank, source["order"], manifest["profile"], search=True)
        records = []
        for seed in plan["pso_seeds"]:
            records.append(pso_run(runtime, objective, row, job, plan, "full_pso", seed, plan["full_budget"]))
            for budget in plan["short_budgets"]:
                records.append(pso_run(runtime, objective, row, job, plan, "random_short_pso", seed, budget))
                for kind in ("gnn", "mlp"):
                    warm = row["allocations"][choice["choices"][kind]]
                    records.append(pso_run(runtime, objective, row, job, plan, kind + "_short_pso", seed, budget, warm))
        cases.append({"scenario_id": row["scenario_id"], "power_dbm": row["power_dbm"], "xi": row["xi"], "rows": records})
    save(path, {"manifest_sha256": sig, "job": job, "bank": info, "choices_sha256": choice["choices_sha256"], "cases": cases})
    del bank, objective
    gc.collect()
    return False


def freeze_searches(manifest, output):
    signature = manifest["manifest_sha256"]
    choice = require_models(manifest, output)
    hashes = {j["id"]: identity(load(Path(output) / "search" / (j["id"] + ".json"), signature))
              for j in groups(manifest, calibration=True)}
    value = {"manifest_sha256": signature, "choices_sha256": choice["choices_sha256"], "groups": hashes,
             "search_freeze_sha256": identity({"choices": choice["choices_sha256"], "groups": hashes})}
    immutable(Path(output) / "search_freeze.json", value, signature)
    return value


def budget_group(runtime, manifest, job, output):
    sig = manifest["manifest_sha256"]
    frozen = load(Path(output) / "search_freeze.json", sig)
    path = Path(output) / "budget" / (job["id"] + ".json")
    old = cached(path, sig)
    if old is not None:
        if old["search_freeze_sha256"] != frozen["search_freeze_sha256"]:
            raise ValueError("Budget cache uses another search freeze")
        return True
    search = load(Path(output) / "search" / (job["id"] + ".json"), sig)
    if identity(search) != frozen["groups"][job["id"]]:
        raise ValueError("PSO search changed after freeze")
    source = proposal_group(output, sig, job["id"])
    c, layout, bank, info = context(runtime, job, manifest["plan"], "budget")
    scorer = CachedAssessment(runtime, c, layout, bank, source["order"], manifest["profile"])
    cases = []
    for row in search["cases"]:
        values = [{"scenario_id": row["scenario_id"], **{key: r[key] for key in ("id", "method", "pso_seed", "budget")},
                   **scorer.assess(row, r["allocation_original_id"], role_family(manifest, "budget"), role_alpha(manifest, "budget"))}
                  for r in row["rows"]]
        cases.append({"scenario_id": row["scenario_id"], "rows": values})
    save(path, {"manifest_sha256": sig, "job": job, "bank": info,
                "search_freeze_sha256": frozen["search_freeze_sha256"], "cases": cases})
    del bank, scorer
    gc.collect()
    return False


def audit_allocations(manifest, output, job):
    sig = manifest["manifest_sha256"]
    protocol = require_protocol(manifest, output)
    models = require_models(manifest, output)
    source = proposal_group(output, sig, job["id"])
    values = []
    for row in source["cases"]:
        for kind in ("gnn", "mlp"):
            values.append({"scenario_id": row["scenario_id"], "method": kind + "_direct", "budget": 0,
                           "pso_seed": None, "variant_id": models["choices"][kind],
                           "allocation_original_id": row["allocations"][models["choices"][kind]]})
    if job["layout_id"] in manifest["plan"]["calibration_layouts"]:
        search = load(Path(output) / "search" / (job["id"] + ".json"), sig)
        frozen = load(Path(output) / "search_freeze.json", sig)
        if identity(search) != frozen["groups"][job["id"]]:
            raise ValueError("Frozen PSO allocations changed before audit")
        chosen_budget = protocol["budget_selection"]["chosen_short_budget"]
        for row in search["cases"]:
            for a in row["rows"]:
                if a["method"] == "full_pso" or a["budget"] == chosen_budget:
                    values.append({"scenario_id": row["scenario_id"], **{key: a[key] for key in
                                   ("id", "method", "pso_seed", "budget", "allocation_original_id")}})
    return source, values


def audit_group(runtime, manifest, job, output):
    sig = manifest["manifest_sha256"]
    protocol = require_protocol(manifest, output)
    path = Path(output) / "audit" / (job["id"] + ".json")
    old = cached(path, sig)
    if old is not None:
        if old["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Audit cache belongs to another selected protocol")
        return True
    source, allocations = audit_allocations(manifest, output, job)
    cases = {r["scenario_id"]: r for r in source["cases"]}
    c, layout, bank, info = context(runtime, job, manifest["plan"], "audit")
    scorer = CachedAssessment(runtime, c, layout, bank, source["order"], manifest["profile"])
    rows = [{**a, **scorer.assess(cases[a["scenario_id"]], a["allocation_original_id"],
                                 role_family(manifest, "audit"), role_alpha(manifest, "audit"))} for a in allocations]
    save(path, {"manifest_sha256": sig, "job": job, "bank": info,
                "protocol_sha256": protocol["protocol_sha256"], "rows": rows})
    require_protocol(manifest, output)
    del bank, scorer
    gc.collect()
    return False


_RUNTIME = None


def initialize_worker(repo, mode, signature):
    global _RUNTIME
    runtime, manifest, _, _ = preflight(repo, mode)
    if manifest["manifest_sha256"] != signature:
        raise ValueError("Worker source/input/environment differs from coordinator")
    _RUNTIME = runtime


def worker_task(role, manifest, job, output):
    return {"selection": selection_group, "search": search_group, "budget": budget_group, "audit": audit_group}[role](
        _RUNTIME, manifest, job, output)


def run_phase(runtime, manifest, output, role, workers, notify=print):
    jobs = groups(manifest, role in ("search", "budget"))
    reused = 0
    functions = {"selection": selection_group, "search": search_group, "budget": budget_group, "audit": audit_group}
    if workers == 1:
        for i, job in enumerate(jobs, 1):
            old = functions[role](runtime, manifest, job, output)
            reused += int(old)
            notify(f"{role.capitalize()} {i}/{len(jobs)}: {job['id']} ({'cache' if old else 'new'})", flush=True)
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=initialize_worker,
                                   initargs=(str(runtime.repo), manifest["plan"]["mode"], manifest["manifest_sha256"]))
        futures = {pool.submit(worker_task, role, manifest, job, str(output)): job for job in jobs}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                old = future.result(); reused += int(old)
                notify(f"{role.capitalize()} {i}/{len(jobs)}: {futures[future]['id']} ({'cache' if old else 'new'})", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    return reused
