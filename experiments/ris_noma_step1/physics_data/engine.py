"""All searches -> global freeze -> all selections -> choice freeze -> audits."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from copy import deepcopy
import gc
from pathlib import Path
from physics_update.evaluator import AllocationEvaluator
from physics_update.graph import statistical_graph
from .design import cases, jobs, load_runtime, root_seed
from .physics import assess, context, pso
from .storage import cached, identity, immutable, save


def case_id(job, index):
    return f"{job['id']}_c{index:02d}"


def load_group(output, role, job, signature):
    value = cached(Path(output) / role / (job["id"] + ".json"), signature)
    if value is None or value["job"] != job:
        raise ValueError(f"Missing or mismatched {role} group: {job['id']}")
    return value


def search_group(runtime, manifest, job, output):
    signature, plan = manifest["manifest_sha256"], manifest["plan"]
    path = Path(output) / "search" / (job["id"] + ".json")
    old = cached(path, signature)
    if old is not None:
        return True
    c, layout, bank, bank_info = context(runtime, job, plan, "search")
    order = runtime.module("channels").public_order(bank)
    rows = []
    for case in cases(plan, root_seed(runtime), job["layout_id"]):
        cc = deepcopy(c)
        cc["total_dbm"] = case["power_dbm"]
        objective = AllocationEvaluator(runtime, cc, layout, bank, order, manifest["profile"], search=True)
        graph = statistical_graph(runtime, cc, layout, bank, order, case["xi"], manifest["profile"])
        sid = case_id(job, case["case_index"])
        proposals = []
        for seed in plan["pso_seeds"]:
            proposal = pso(runtime, objective, case, job, plan, seed)
            proposal["id"] = f"{sid}_p{seed}"
            proposals.append(proposal)
        rows.append({"scenario_id": sid, **case, "graph": graph, "graph_sha256": identity(graph),
                     "domain": objective.domain.to_dict(), "proposals": proposals})
    save(path, {"manifest_sha256": signature, "job": job, "bank": bank_info,
                "order": order.tolist(), "cases": rows})
    del bank, objective
    gc.collect()
    return False


def search_digest(group):
    # Dong bang allocation va feature, khong dua thoi gian do vao scientific ID.
    return {"job": group["job"], "order": group["order"], "cases": [
        {"scenario_id": row["scenario_id"], "case_index": row["case_index"], "power_dbm": row["power_dbm"],
         "xi": row["xi"], "graph_sha256": row["graph_sha256"], "domain": row["domain"],
         "proposals": [{k: p[k] for k in ("id", "seed", "allocation_original_id", "search_feasible")}
                       for p in row["proposals"]]} for row in group["cases"]]}


def freeze_searches(output, manifest):
    signature = manifest["manifest_sha256"]
    groups = {job["id"]: identity(search_digest(load_group(output, "search", job, signature)))
              for job in jobs(manifest["plan"])}
    value = {"manifest_sha256": signature, "proposals_sha256": identity(groups), "groups": groups,
             "candidate_count": manifest["counts"]["planned_pso_runs"], "graph_count": manifest["counts"]["scenarios"]}
    immutable(Path(output) / "proposals.json", value, signature)
    return value["proposals_sha256"]


def require_search_freeze(output, signature, expected=None):
    frozen = cached(Path(output) / "proposals.json", signature)
    if (frozen is None or identity(frozen["groups"]) != frozen["proposals_sha256"]
            or (expected is not None and frozen["proposals_sha256"] != expected)):
        raise ValueError("Candidate/feature freeze is missing or altered")
    return frozen


def choose_case(search_case, selection_rows):
    by_id = {p["id"]: p for p in search_case["proposals"]}
    eligible = [r for r in selection_rows if r["passed"] and by_id[r["id"]]["search_feasible"]]
    return min(eligible, key=lambda r: (-r["bob_rate"], by_id[r["id"]]["seed"], r["id"]))["id"] if eligible else None


def selection_group(runtime, manifest, job, output):
    signature, plan = manifest["manifest_sha256"], manifest["plan"]
    frozen = require_search_freeze(output, signature)
    path = Path(output) / "selection" / (job["id"] + ".json")
    old = cached(path, signature)
    if old is not None:
        if old["proposals_sha256"] != frozen["proposals_sha256"]:
            raise ValueError("Selection refers to another candidate pool")
        return True
    search = load_group(output, "search", job, signature)
    if identity(search_digest(search)) != frozen["groups"][job["id"]]:
        raise ValueError("Search content changed after its global freeze")
    c, layout, bank, bank_info = context(runtime, job, plan, "selection")
    selected = []
    for row in search["cases"]:
        cc = deepcopy(c)
        cc["total_dbm"] = row["power_dbm"]
        assessments = [{"id": p["id"], **assess(runtime, cc, layout, bank, search["order"],
                       p["allocation_original_id"], row["xi"], manifest, "selection")} for p in row["proposals"]]
        selected.append({"scenario_id": row["scenario_id"], "rows": assessments,
                         "selected_id": choose_case(row, assessments)})
    save(path, {"manifest_sha256": signature, "job": job, "bank": bank_info,
                "proposals_sha256": frozen["proposals_sha256"], "cases": selected})
    require_search_freeze(output, signature, frozen["proposals_sha256"])
    del bank
    gc.collect()
    return False


def freeze_selections(output, manifest):
    signature = manifest["manifest_sha256"]
    selections = [load_group(output, "selection", job, signature) for job in jobs(manifest["plan"])]
    choices = {row["scenario_id"]: row["selected_id"] for group in selections for row in group["cases"]}
    value = {"manifest_sha256": signature, "proposals_sha256": require_search_freeze(output, signature)["proposals_sha256"],
             "selection_records_sha256": identity(selections), "choices_sha256": identity(choices), "choices": choices}
    immutable(Path(output) / "selection_freeze.json", value, signature)
    return value


def require_selection_freeze(output, signature):
    value = cached(Path(output) / "selection_freeze.json", signature)
    if value is None or value["choices_sha256"] != identity(value["choices"]):
        raise ValueError("Label choices were not frozen before audit")
    require_search_freeze(output, signature, value["proposals_sha256"])
    return value


def audit_group(runtime, manifest, job, output):
    signature, plan = manifest["manifest_sha256"], manifest["plan"]
    frozen = require_selection_freeze(output, signature)
    path = Path(output) / "audit" / (job["id"] + ".json")
    old = cached(path, signature)
    if old is not None:
        if old["choices_sha256"] != frozen["choices_sha256"]:
            raise ValueError("Audit refers to another selection freeze")
        return True
    search = load_group(output, "search", job, signature)
    search_freeze = require_search_freeze(output, signature, frozen["proposals_sha256"])
    if identity(search_digest(search)) != search_freeze["groups"][job["id"]]:
        raise ValueError("Search content changed before audit")
    c, layout, bank, bank_info = context(runtime, job, plan, "audit")
    rows = []
    for case in search["cases"]:
        selected = frozen["choices"][case["scenario_id"]]
        if selected is None:
            continue
        proposal = next(p for p in case["proposals"] if p["id"] == selected)
        cc = deepcopy(c)
        cc["total_dbm"] = case["power_dbm"]
        value = assess(runtime, cc, layout, bank, search["order"], proposal["allocation_original_id"], case["xi"], manifest, "audit")
        rows.append({"scenario_id": case["scenario_id"], "selected_id": selected, **value})
    # Audit chi ghi ket qua; khong sua choice va khong loai nhan da duoc chon.
    save(path, {"manifest_sha256": signature, "job": job, "bank": bank_info,
                "choices_sha256": frozen["choices_sha256"], "rows": rows})
    require_selection_freeze(output, signature)
    del bank
    gc.collect()
    return False


_RUNTIME = None


def initialize_worker(repo):
    global _RUNTIME
    _RUNTIME, _ = load_runtime(repo)


def worker_task(role, manifest, job, output):
    functions = {"search": search_group, "selection": selection_group, "audit": audit_group}
    return functions[role](_RUNTIME, manifest, job, output)


def run_phase(runtime, manifest, output, role, workers, notify):
    functions = {"search": search_group, "selection": selection_group, "audit": audit_group}
    group_jobs = jobs(manifest["plan"])
    reused = 0
    if workers == 1:
        for i, job in enumerate(group_jobs, 1):
            old = functions[role](runtime, manifest, job, output)
            reused += int(old)
            notify(f"{role.capitalize()} {i}/{len(group_jobs)}: {job['id']} ({'cache' if old else 'new'})")
    else:
        # spawn hoat dong tren Windows; RNG chi phu thuoc job, khong phu thuoc worker.
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                   initializer=initialize_worker, initargs=(str(runtime.repo),))
        futures = {}
        try:
            futures = {pool.submit(worker_task, role, manifest, job, str(output)): job for job in group_jobs}
            for i, future in enumerate(as_completed(futures), 1):
                old = future.result()
                reused += int(old)
                notify(f"{role.capitalize()} {i}/{len(group_jobs)}: {futures[future]['id']} ({'cache' if old else 'new'})")
        except BaseException:
            for future in futures:
                future.cancel()
            # Chi doi cac nhom dang chay ket thuc; khong chay tiep hang doi sau Ctrl+C.
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)
    return reused


def run(runtime, manifest, output, workers, notify=print):
    reused = run_phase(runtime, manifest, output, "search", workers, notify)
    digest = freeze_searches(output, manifest)
    notify(f"Frozen all {manifest['counts']['planned_pso_runs']} proposals and search-only features")
    run_phase(runtime, manifest, output, "selection", workers, notify)
    choices = freeze_selections(output, manifest)
    notify(f"Frozen label choices: {sum(x is not None for x in choices['choices'].values())}; starting independent audit")
    run_phase(runtime, manifest, output, "audit", workers, notify)
    per_group = manifest["plan"]["cases_per_layout_K"] * len(manifest["plan"]["pso_seeds"])
    return {"pso_runs_reused_from_cache": reused * per_group,
            "pso_runs_executed_this_invocation": manifest["counts"]["planned_pso_runs"] - reused * per_group,
            "proposals_sha256": digest}
