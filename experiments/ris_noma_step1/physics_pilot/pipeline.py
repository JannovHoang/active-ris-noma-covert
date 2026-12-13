"""Search -> global proposal freeze -> independent selection -> final pilot audit."""
from copy import deepcopy
import gc
import time
import numpy as np
from physics_update.allocations import encode, decode
from physics_update.evaluator import AllocationEvaluator, assess_allocation
from physics_update.radio import allocation_domain, read_profile, RadioState, rf_report
from .proposals import ArchivedModels, entropy, run_pso
from .setup import METHODS, jobs, counts
from .storage import read, save, cached, identity


def geometry_only(runtime, job, samples):
    specification = read(runtime.development / "inputs/stage_plan.json")["geometry_spec"]
    c, layout, meta = runtime.module("continuous_data").geometry_from(
        specification, read(runtime.development / "inputs/physics.json"),
        read(runtime.development / "inputs/dataset.json"), job, samples)
    c["total_dbm"] = job["power_dbm"]
    return c, layout, meta


def context(runtime, job, plan, role):
    root = read(runtime.development / "inputs/physics.json")["base_config"]["root_seed"]
    fields = [root, job["layout_id"], job["n_public"], plan["streams"][role], 0]
    start = time.perf_counter()
    c, layout, bank, meta = runtime.context(job, plan[role + "_samples"], fields)
    c["total_dbm"] = job["power_dbm"]
    return c, layout, bank, {"entropy": fields, "samples": c["n_fading"],
                           "seconds": time.perf_counter() - start, "role": role}


def proposal_id(job, model_seed, method):
    return f"{job['id']}_s{model_seed}_{method}"


def search_group(runtime, models, job, plan, profile, output, signature):
    path = output / "search" / (job["id"] + ".json")
    previous = cached(path, signature)
    if previous is not None:
        return previous, True
    c, layout, bank, bank_info = context(runtime, job, plan, "search")
    order = runtime.module("channels").public_order(bank)
    objective = AllocationEvaluator(runtime, c, layout, bank, order, profile, search=True)
    rows, diagnostic = [], []
    for pair in plan["seed_pairs"]:
        seed, pseed = pair["model_seed"], pair["pso_seed"]
        predictions = {kind: models.predict(kind, seed, c, layout, bank, order, job["xi"], profile) for kind in ("mlp", "gnn")}
        for kind, prediction in predictions.items():
            calibrated = prediction["unprojected_calibrated"]
            raw_point = objective.evaluate_allocation(calibrated, job["xi"])
            diagnostic.append({"id": proposal_id(job, seed, kind + "_unprojected"), "method": kind + "_unprojected",
                               "model_seed": seed, "pso_seed": pseed, "budget": 0, "diagnostic": True,
                               "allocation": calibrated, "prediction": prediction,
                               "search_bob_rate": raw_point.score, "search_feasible": raw_point.feasible,
                               "search_violation": raw_point.violation, "objective_evaluations": 0})
        for method in METHODS:
            budget = plan["full_budget"] if method == "full_pso" else plan["short_budget"] if "pso" in method else 0
            prediction = predictions["mlp" if method.startswith("mlp") else "gnn"] if method.startswith(("mlp", "gnn")) else None
            if budget:
                warm = prediction["projected_allocation"] if prediction is not None else None
                y, info = run_pso(runtime, objective, job["xi"], budget, plan, c, job, pseed, warm)
            else:
                y = np.asarray(prediction["projected_allocation"], float)
                result = objective.evaluate_allocation(y, job["xi"])
                info = {"objective_evaluations": 0, "diagnostic_point_evaluations": 1,
                        "search_feasible": result.feasible, "search_violation": result.violation,
                        "search_bob_rate": result.score, "search_dep_gamma": result.metrics["dep_min"]}
            back = decode(encode(y, order, objective.domain), order, objective.domain)
            np.testing.assert_allclose(back, y, atol=2e-14, rtol=0)
            rows.append({"id": proposal_id(job, seed, method), "method": method, "model_seed": seed,
                         "pso_seed": pseed, "budget": budget, "diagnostic": False, "allocation": y.tolist(),
                         "prediction": prediction, **info})
    for pair in plan["seed_pairs"]:
        pso_rows = [r for r in rows if r["model_seed"] == pair["model_seed"] and r["budget"]]
        if len({r["base_initial_swarm_sha256"] for r in pso_rows}) != 1:
            raise ArithmeticError("Paired PSO runs did not share the same base swarm")
    result = {"manifest_sha256": signature, "job": job, "order": order.tolist(), "bank": bank_info,
              "domain": objective.domain.to_dict(), "layout_eligible_search": objective.layout_eligible,
              "rows": rows + diagnostic, "search_pool_fixed": True}
    save(path, result)
    del bank, objective
    gc.collect()
    return result, False


def freeze(output, signature, searches):
    # Dong bang toan bo ung vien TRUOC khi sinh bank selection hoac audit.
    ordered = [{"id": row["id"], "allocation": row["allocation"], "job_id": group["job"]["id"],
                "order": group["order"], "method": row["method"], "model_seed": row["model_seed"],
                "diagnostic": row["diagnostic"]}
               for group in searches for row in group["rows"]]
    candidate_hash = identity(ordered)
    value = {"manifest_sha256": signature, "proposals_sha256": candidate_hash, "proposals": ordered}
    path = output / "proposals.json"
    previous = cached(path, signature)
    if previous is not None:
        if previous != value:
            raise ValueError("Frozen candidates changed; do not reuse selection/audit")
    else:
        save(path, value)
    return candidate_hash


def verify_freeze(output, signature, expected):
    value = cached(output / "proposals.json", signature)
    if value is None or value["proposals_sha256"] != expected or identity(value["proposals"]) != expected:
        raise ValueError("Candidate freeze failed integrity verification")


def bank_assessment(runtime, search, plan, profile, role, output, signature, frozen):
    path = output / role / (search["job"]["id"] + ".json")
    verify_freeze(output, signature, frozen)
    previous = cached(path, signature)
    if previous is not None:
        if previous["proposals_sha256"] != frozen:
            raise ValueError("Audit belongs to a different frozen pool")
        return previous
    c, layout, bank, bank_info = context(runtime, search["job"], plan, role)
    settings = counts(plan)
    memo, rows = {}, []
    started = time.perf_counter()
    for proposal in search["rows"]:
        key = tuple(proposal["allocation"])
        if key not in memo:
            memo[key] = assess_allocation(runtime, c, layout, bank, search["order"], proposal["allocation"],
                                         search["job"]["xi"], profile, settings["proposal_family_per_group"],
                                         settings["alpha_per_group_and_role"])
        assessment = memo[key]
        rows.append({"id": proposal["id"], "method": proposal["method"], "model_seed": proposal["model_seed"],
                     "diagnostic": proposal["diagnostic"], "budget": proposal["budget"], **assessment})
    choice = None
    if role == "selection":
        valid = [r for r in rows if r["method"] == "full_pso" and r["passed"]]
        if valid:
            choice = min(valid, key=lambda row: (-row["bob_rate"], row["model_seed"], row["id"]))["id"]
    result = {"manifest_sha256": signature, "proposals_sha256": frozen, "job": search["job"],
              "bank": bank_info, "rows": rows, "selected_full_pso_id": choice,
              "assessment_seconds": time.perf_counter() - started, "unique_allocations": len(memo)}
    save(path, result)
    verify_freeze(output, signature, frozen)
    del bank
    gc.collect()
    return result


def run(runtime, manifest, output, signature, notify=print):
    plan = manifest["plan"]
    profile = read_profile()
    models = ArchivedModels(runtime, plan["seed_pairs"])
    groups = jobs(plan)
    searches = []
    executed = 0
    reused = 0
    for i, job in enumerate(groups, 1):
        notify(f"Search {i}/{len(groups)}: {job['id']}, P={job['power_dbm']}, DEP={job['xi']}")
        record, reuse = search_group(runtime, models, job, plan, profile, output, signature)
        searches.append(record)
        if reuse:
            reused += 4 * len(plan["seed_pairs"])
        else:
            executed += 4 * len(plan["seed_pairs"])
    frozen = freeze(output, signature, searches)
    notify(f"Frozen {sum(len(g['rows']) for g in searches)} proposals; starting independent selection")
    selections = []
    for i, group in enumerate(searches, 1):
        notify(f"Selection {i}/{len(groups)}: {group['job']['id']}")
        selections.append(bank_assessment(runtime, group, plan, profile, "selection", output, signature, frozen))
    # selection choices da duoc luu truoc khi doc bat ky audit outcome nao.
    selection_freeze = {"manifest_sha256": signature, "proposals_sha256": frozen,
                        "selection_sha256": identity(selections),
                        "chosen": {g["job"]["id"]: g["selected_full_pso_id"] for g in selections}}
    old = cached(output / "selection_freeze.json", signature)
    if old is not None and old != selection_freeze:
        raise ValueError("Selection records changed after freeze")
    if old is None:
        save(output / "selection_freeze.json", selection_freeze)
    audits = []
    for i, group in enumerate(searches, 1):
        notify(f"Audit {i}/{len(groups)}: {group['job']['id']}")
        audits.append(bank_assessment(runtime, group, plan, profile, "audit", output, signature, frozen))
    return {"searches": searches, "selections": selections, "audits": audits,
            "executed": executed, "reused": reused, "proposals_sha256": frozen}
