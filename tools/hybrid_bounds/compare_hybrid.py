"""Compare six frozen-model allocation methods with and without the public-QoS cap.

Fresh development layouts only. The saved 7h models, normalizers and physical
snapshot stay read-only. All proposals are frozen before independent audit.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from copy import deepcopy
import gc
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

# Khong ghi bytecode vao source_snapshot hoac cac bo cong cu da co.
sys.dont_write_bytecode = True
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
SCHEMA = "frozen_hybrid_bounds_v1"
DOMAINS = ("legacy", "qos_bound")
METHODS = ("full_pso", "random_short_pso", "mlp_direct", "gnn_direct", "mlp_short_pso", "gnn_short_pso")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8-sig").encode()).hexdigest()


def dependencies(bounds_path=None, covariance_path=None):
    path = Path(bounds_path).resolve() if bounds_path else HERE.parent / "power_bounds"
    if not (path / "compare_bounds.py").is_file():
        raise ValueError(f"Keep the existing power_bounds folder beside hybrid_bounds: {path}")
    sys.path.insert(0, str(path))
    bounds = importlib.import_module("compare_bounds")
    if Path(bounds.__file__).resolve().parent != path:
        raise ValueError("Imported compare_bounds from another folder")
    pilot, helper = bounds.load_pilot(covariance_path)
    return bounds, pilot, helper


def load_neural_modules(dev, runtime, modules):
    import torch
    for key, name in (("graph", "multik_graph"), ("neural", "multik_models"),
                      ("checkpoints", "curve_models"), ("training", "learning_train")):
        module = importlib.import_module("ris_noma." + name)
        if not Path(module.__file__).resolve().is_relative_to(runtime):
            raise ValueError("Neural inference must use the saved physical runtime")
        modules[key] = module
    # Nap nguyen ham corrected qua AST; khong khoi dong CLI step7h hay sua file.
    source = ast.parse((dev / "source_snapshot/step7h/physics.py").read_text(encoding="utf-8"))
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "corrected")
    namespace = {"np": np, "physical_allocation": modules["core"].physical_allocation}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "<saved_delta_correction>", "exec"), namespace)
    modules["saved_physics"] = SimpleNamespace(corrected=namespace["corrected"])
    modules["torch"] = torch
    modules["training"].configure_runtime(0, 1, "cpu")


def jobs_for(config):
    return {s["job_id"]: {"id": s["job_id"], "layout_id": s["layout_id"],
            "n_public": s["n_public"], "split": "validation", "regime": "fresh_development"}
            for s in config["cases"]}


def preflight(bounds, pilot, helper, development, plan_path, mode):
    dev, runtime, _, old_info = helper.preflight(development)
    archive, plan = read(dev / "plan.json"), read(plan_path)
    pilot.validate_archive(dev, archive)
    if plan.get("schema") != SCHEMA or plan["development_plan_sha256"] != digest(dev / "plan.json"):
        raise ValueError("The hybrid plan belongs to another saved development experiment")
    if plan["models_json_sha256"] != digest(dev / "models.json"):
        raise ValueError("The six frozen models or their normalization records changed")
    if plan["domains"] != list(DOMAINS) or plan["methods"] != list(METHODS):
        raise ValueError("The declared method/domain comparison changed")
    if plan["replicates"] != archive["settings"]["replicates"] or plan["full_budget"] != 1800 or plan["short_budget"] != 150:
        raise ValueError("Keep the saved paired seeds and declared 1800/150 budgets")
    if plan["layout_ids"] != list(range(8200, 8212)) or plan["public_counts"] != [2, 3, 4, 5, 6] or len(plan["cases"]) != 60:
        raise ValueError("Use the declared twelve new development layouts and K=2..6")
    if len(set(plan["streams"].values())) != 4 or any(v < 10900 for v in plan["streams"].values()):
        raise ValueError("Use fresh distinct input/PSO/quick-audit/full-audit streams")
    refs = read(dev / "models.json")
    expected = {f"{kind}_s{rep['training_seed']}" for rep in plan["replicates"] for kind in ("gnn", "mlp")}
    if set(refs) != expected:
        raise ValueError("Exactly six existing selected checkpoints are required")
    modules = pilot.load_modules(helper, runtime)
    load_neural_modules(dev, runtime, modules)
    old_ids = {j["layout_id"] for j in archive["jobs"]} | set(archive.get("test_layout_ids", [])) | set(range(8100, 8104))
    for values in read(dev / "inputs/dataset.json")["config"]["splits"].values():
        old_ids.update(values)
    models, cold = {}, {}
    for name, ref in refs.items():
        path = (dev / ref["path"]).resolve()
        if not path.is_relative_to(dev / "models") or not path.is_file() or digest(path) != ref["sha256"]:
            raise ValueError(f"Frozen checkpoint hash mismatch: {name}")
        started = time.perf_counter()
        model, saved = modules["checkpoints"].load_model(path)
        cold[name] = time.perf_counter() - started
        if saved["normalization"] != ref["normalization"] or saved["epoch"] != ref["epoch"]:
            raise ValueError("Checkpoint metadata differs from models.json")
        if saved["seed"] != ref["seed"] or saved["model_kind"] != ref["kind"]:
            raise ValueError("Checkpoint seed/kind differs from its selected model")
        if saved["bounds"] != {"mb": [.05, .49], "s": [.05, .95]}:
            raise ValueError("Keep the trained network head bounds unchanged")
        old_ids.update(saved["training_layout_ids"])
        models[name] = model
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    geometry = read(dev / "inputs/stage_plan.json")["geometry_spec"]
    by_layout = defaultdict(list)
    for spec in plan["cases"]:
        if spec["layout_id"] in old_ids or spec["job_id"] != f"validation_l{spec['layout_id']:06d}_k{spec['n_public']}":
            raise ValueError("Fresh development IDs overlap saved data or have a mismatched job ID")
        by_layout[spec["layout_id"]].append(spec)
    if sorted(by_layout) != plan["layout_ids"]:
        raise ValueError("Fresh layout list differs from the plan")
    for lid, specs in by_layout.items():
        schedule = modules["continuous"].parameter_cases(geometry["config"], root_seed, lid)
        rule = plan["selection_rules"][str(lid)]
        field = "xi" if "xi" in rule else "power_dbm"
        selected = sorted(schedule, key=lambda x: (x[field], x["case_index"]), reverse=rule.startswith("max"))[0]
        if sorted(s["n_public"] for s in specs) != plan["public_counts"]:
            raise ValueError("Every layout must contain exactly K=2..6")
        for spec in specs:
            if any(spec[k] != selected[k] for k in ("case_index", "power_dbm", "xi")):
                raise ValueError("Case selection must depend on declared inputs only")
    specs = plan["cases"] if mode == "full" else plan["cases"][:5]
    reps = plan["replicates"] if mode == "full" else plan["replicates"][:1]
    if len(reps) * len(DOMAINS) * len(METHODS) > archive["certificate_pool_size"] or len(specs) > archive["certificate_groups_upper_bound"]:
        raise ValueError("Pilot exceeds the inherited conservative certificate family")
    info = {**old_info, "mode": mode, "cases": len(specs), "layouts": len({s["layout_id"] for s in specs}),
        "public_counts": [2, 3, 4, 5, 6], "frozen_checkpoints": len(models), "torch": modules["torch"].__version__,
        "planned_pso_runs": len(specs) * len(reps) * len(DOMAINS) * 4,
        "planned_direct_rows": len(specs) * len(reps) * len(DOMAINS) * 2,
        "planned_physical_rows": len(specs) * len(reps) * len(DOMAINS) * len(METHODS),
        "planned_objective_evaluations": len(specs) * len(reps) * len(DOMAINS) * (1800 + 3 * 150),
        "planned_domain_pairs": len(specs) * len(reps) * len(METHODS),
        "search_samples": archive["settings"]["search_samples"], "audit_samples": archive["settings"]["audit_samples"],
        "fresh_audit_stream": plan["streams"]["audit_" + mode], "new_training_runs": 0, "final_test_used": False}
    return dev, runtime, archive, plan, modules, refs, models, cold, specs, reps, info


def project_cap(values, cap, core, original_bounds):
    # Chi doi output sau suy luan; khong doi sigmoid, weights hay normalizer.
    source = np.asarray(values, float).copy()
    core.physical_allocation(source, len(source) - 2, original_bounds)
    if source[0] <= cap:
        return source, False
    result = source.copy()
    result[0] = cap
    result[1:-1] *= (1 - cap) / (1 - source[0])
    return core.physical_allocation(result, len(values) - 2, original_bounds), True


def run_observed(modules, observed, xi, settings, entropy, initial=None):
    # Bo quan sat chi ghi pbest/gbest; optimizer van la PSO goc trong snapshot.
    pso, n, dimensions = modules["pso"], settings.swarm_size, observed.k + 1
    personal_positions = np.zeros((n, dimensions))
    personal_outcomes, best, best_position = [None] * n, None, None
    positions_in_sweep, trace, initial_swarm, count = [], [], [], 0
    trajectory = hashlib.sha256()

    def evaluate(z):
        nonlocal count, best, best_position
        outcome = observed.evaluate(z, xi)
        i = count % n
        trajectory.update(np.asarray(z, dtype="<f8").tobytes())
        positions_in_sweep.append(z.copy())
        if count < n:
            initial_swarm.append(z.copy())
        if pso.better(outcome, personal_outcomes[i]):
            personal_outcomes[i], personal_positions[i] = outcome, z
        count += 1
        if count % n == 0:
            for j, incumbent in enumerate(personal_outcomes):
                if pso.better(incumbent, best):
                    best, best_position = incumbent, personal_positions[j].copy()
            trace.append({"sweep": count // n, "positions_sha256": hashlib.sha256(np.asarray(positions_in_sweep, dtype="<f8").tobytes()).hexdigest(),
                "pbest_sha256": hashlib.sha256(np.asarray(personal_positions, dtype="<f8").tobytes()).hexdigest(),
                "gbest_score": best.score, "gbest_violation": best.violation, "gbest_feasible": best.feasible})
            positions_in_sweep.clear()
        return outcome

    started = time.perf_counter()
    result = pso.optimize(evaluate, dimensions, settings, np.random.default_rng(np.random.SeedSequence(entropy)), initial_positions=initial)
    seconds = time.perf_counter() - started
    if count != n * settings.sweeps or result.evaluations != count or not np.array_equal(result.position, best_position):
        raise ArithmeticError("PSO observer/budget differs from the original optimizer")
    for h, t in zip(result.history, trace):
        if h["gbest_score"] != t["gbest_score"] or h["gbest_violation"] != t["gbest_violation"]:
            raise ArithmeticError("PSO history differs from the passive observer")
    return result, trace, trajectory.hexdigest(), np.asarray(initial_swarm), seconds


def search_group(bounds, pilot, helper, dev, archive, plan, modules, refs, models, spec, job, reps, output, manifest_sha):
    path = output / "search" / (job["id"] + ".json")
    saved = pilot.committed(helper, path)
    if saved is not None:
        if saved["manifest_sha256"] != manifest_sha:
            raise ValueError("Search cache belongs to another manifest")
        return saved, True
    if (output / "allocations_frozen.json").exists():
        raise ValueError("Cannot generate search proposals after audit authorization")
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    entropy = [root_seed, spec["layout_id"], spec["n_public"], plan["streams"]["search"]]
    started = time.perf_counter()
    c, layout, bank, geometry = pilot.generate_bank(dev, archive, modules, job, archive["settings"]["search_samples"], entropy)
    input_seconds = time.perf_counter() - started
    radio = dict(c, total_dbm=spec["power_dbm"])
    order = modules["channels"].public_order(bank)
    started = time.perf_counter()
    # Feature luon dung bounds cu nhu checkpoint da hoc, cung graph cho hai mien.
    graph = modules["graph"].statistical_graph(radio, layout, bank, order, spec["xi"])
    graph_seconds = time.perf_counter() - started
    configurations, caps, forecasts, rows = {}, {}, {}, []
    for domain in DOMAINS:
        configurations[domain], caps[domain] = bounds.domain_config(radio, domain, archive["settings"]["search_qos_margin"])
    for rep in reps:
        seed = rep["training_seed"]
        for kind in ("gnn", "mlp"):
            name = f"{kind}_s{seed}"
            # Warm-up khong cap nhat weights; tach khoi thoi gian forward am.
            modules["neural"].predict(models[name], [graph], refs[name]["normalization"])
            started = time.perf_counter()
            raw = modules["neural"].predict(models[name], [graph], refs[name]["normalization"])[0]
            forward = time.perf_counter() - started
            started = time.perf_counter()
            corrected = modules["saved_physics"].corrected(raw, refs[name]["delta"], radio["bounds"])
            correction = time.perf_counter() - started
            forecasts[name] = {"raw": raw, "corrected": corrected, "forward_seconds": forward, "correction_seconds": correction}
        pso_entropy = [root_seed, spec["layout_id"], spec["n_public"], plan["streams"]["pso"], rep["pso_seed"], spec["case_index"]]
        choices = [(domain, method) for domain in DOMAINS for method in METHODS]
        rotation = (seed + spec["layout_id"] + spec["case_index"]) % len(choices)
        matched = {}
        for domain, method in choices[rotation:] + choices[:rotation]:
            cfg, cap = configurations[domain], caps[domain]
            kind = "gnn" if method.startswith("gnn") else "mlp" if method.startswith("mlp") else None
            name = f"{kind}_s{seed}" if kind else None
            forecast = forecasts.get(name)
            initial, predicted, projected, projection_seconds = None, None, False, 0.
            if kind:
                started = time.perf_counter()
                if domain == "qos_bound":
                    predicted, projected = project_cap(forecast["corrected"], cap["mb_upper"], modules["core"], radio["bounds"])
                else:
                    predicted = forecast["corrected"].copy()
                projection_seconds = time.perf_counter() - started
            budget = plan["full_budget"] if method == "full_pso" else 0 if method.endswith("direct") else plan["short_budget"]
            warm = kind is not None and budget > 0
            row = {**spec, **cap, "variant": domain, "method": method, "budget": budget,
                "id": f"{job['id']}_c{spec['case_index']:03d}_s{seed}_{domain}_{method}",
                "training_seed": seed if kind else None, "replicate": seed, "pso_seed": rep["pso_seed"],
                "regime": "unseen_k" if spec["n_public"] == 6 else "seen_k", "order": order.tolist(),
                "checkpoint_sha256": refs[name]["sha256"] if kind else None, "delta": refs[name]["delta"] if kind else 0.,
                "raw_network_allocation": forecast["raw"].tolist() if kind else None,
                "delta_corrected_allocation": forecast["corrected"].tolist() if kind else None,
                "prediction_after_cap": predicted.tolist() if kind else None, "prediction_cap_applied": projected,
                "graph_seconds": graph_seconds if kind else 0., "forward_seconds": forecast["forward_seconds"] if kind else 0.,
                "correction_seconds": forecast["correction_seconds"] if kind else 0., "projection_seconds": projection_seconds,
                "input_bank_seconds": input_seconds, "warm_particles": int(warm), "pso_entropy": pso_entropy if budget else None}
            if budget:
                if warm:
                    _, center = modules["core"].original_allocation(predicted[0], predicted[1:-1][order], predicted[-1], order, cfg["bounds"])
                    initial = center[None, :]
                settings = pilot.settings_for(archive, budget, modules["pso"])
                started = time.perf_counter()
                base = pilot.make_objective(modules, cfg, layout, bank, order, archive["settings"]["search_qos_margin"], "with_covariance")
                setup_seconds = time.perf_counter() - started
                observed = bounds.LoggedObjective(base, cap, settings.swarm_size)
                result, trace, trajectory, initial_swarm, seconds = run_observed(modules, observed,
                    spec["xi"] + archive["settings"]["search_dep_margin"], settings, pso_entropy, initial)
                mb, public, split = modules["core"].decode_allocation(result.position, spec["n_public"], cfg["bounds"])
                allocation, _ = modules["core"].original_allocation(mb, public, split, order, cfg["bounds"])
                row.update(allocation=allocation.tolist(), position=result.position.tolist(), objective_evaluations=result.evaluations,
                    feasible_evaluations=result.feasible_evaluations, feasible_evaluation_fraction=result.feasible_evaluations / result.evaluations,
                    evaluations_until_first_feasible=observed.first_feasible, evaluations_above_qos_cap=observed.above_qos_cap,
                    search_feasible=result.outcome.feasible, search_rate=result.outcome.score, search_violation=result.outcome.violation,
                    search_dep_gamma=result.outcome.metrics["dep_min"], search_layout_eligible=base.layout_eligible,
                    initial_swarm_sha256=pilot.array_digest(initial_swarm),
                    random_background_sha256=pilot.array_digest(initial_swarm[1:]),
                    initial_physical_swarm_sha256=pilot.array_digest(observed.initial_allocations),
                    trajectory_sha256=trajectory, trace=trace, history=result.history,
                    objective_setup_seconds=setup_seconds, pso_seconds_with_observer=seconds)
            else:
                row.update(allocation=predicted.tolist(), objective_evaluations=0, feasible_evaluations=0,
                    feasible_evaluation_fraction=None, evaluations_until_first_feasible=None, evaluations_above_qos_cap=0,
                    search_feasible=None, search_rate=None, search_violation=None, search_dep_gamma=None,
                    initial_swarm_sha256=None, random_background_sha256=None, initial_physical_swarm_sha256=None,
                    trajectory_sha256=None, trace=[], history=[], objective_setup_seconds=0., pso_seconds_with_observer=0.)
            row["allocation_seconds_excluding_input_bank"] = sum(row[k] for k in ("graph_seconds", "forward_seconds",
                "correction_seconds", "projection_seconds", "objective_setup_seconds", "pso_seconds_with_observer"))
            row["allocation_seconds_with_input_bank"] = row["allocation_seconds_excluding_input_bank"] + input_seconds
            matched[(domain, method)] = row
            rows.append(row)
        backgrounds = {r["random_background_sha256"] for r in matched.values() if r["budget"]}
        if len(backgrounds) != 1:
            raise ArithmeticError("The 29 random normalized background particles differ")
        for method in METHODS:
            old, new = matched[("legacy", method)], matched[("qos_bound", method)]
            if old["mb_upper"] == new["mb_upper"] and (old["trajectory_sha256"] != new["trajectory_sha256"] or old["allocation"] != new["allocation"]):
                raise ArithmeticError("A nonbinding cap changed the trajectory or allocation")
    record = {"manifest_sha256": manifest_sha, "search_entropy": entropy, "graph": graph,
        "receiver_xy": layout.receiver_xy.tolist(), "los_sha256": geometry.get("los_sha256"), "rows": rows}
    pilot.commit(helper, path, record)
    del bank
    gc.collect()
    return record, False


def table(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for values, rr in sorted(groups.items()):
        passing = [r["bob_rate"] for r in rr if r["passed"]]
        first = [r["evaluations_until_first_feasible"] for r in rr if r["evaluations_until_first_feasible"] is not None]
        fractions = [r["feasible_evaluation_fraction"] for r in rr if r["budget"]]
        output.append({**dict(zip(keys, values)), "runs": len(rr), "passed": sum(r["passed"] for r in rr),
            "pass_rate": float(np.mean([r["passed"] for r in rr])),
            "mean_gated_bob_rate": float(np.mean([r["gated_bob_rate"] for r in rr])),
            "mean_rate_passed": float(np.mean(passing)) if passing else None,
            "predictions_capped": sum(r["prediction_cap_applied"] for r in rr),
            "mean_feasible_evaluation_fraction": float(np.mean(fractions)) if fractions else None,
            "runs_with_search_feasible_candidate": len(first),
            "mean_first_feasible_eval_conditional": float(np.mean(first)) if first else None,
            "mean_allocation_seconds_excluding_input_bank": float(np.mean([r["allocation_seconds_excluding_input_bank"] for r in rr])),
            "mean_allocation_seconds_with_input_bank": float(np.mean([r["allocation_seconds_with_input_bank"] for r in rr]))})
    return output


def bootstrap_contrast(rows, a_method, b_method, domain, regime, seed, resamples):
    # Lay mau theo cum layout; khong coi cac K/seed cung layout la doc lap.
    selected = [r for r in rows if r["variant"] == domain and (regime == "all" or r["regime"] == regime)]
    lookup = {(r["job_id"], r["replicate"], r["method"]): r for r in selected}
    clusters = defaultdict(list)
    for r in selected:
        if r["method"] != a_method:
            continue
        b = lookup[(r["job_id"], r["replicate"], b_method)]
        clusters[r["layout_id"]].append([r["gated_bob_rate"] - b["gated_bob_rate"], float(r["passed"]) - float(b["passed"])])
    values = np.asarray([np.mean(clusters[k], axis=0) for k in sorted(clusters)])
    average = values.mean(axis=0)
    if len(values) < 2:
        lower = upper = [None, None]
    else:
        rng = np.random.default_rng(seed)
        draws = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
        lower, upper = np.quantile(draws, [.025, .975], axis=0)
    return {"variant": domain, "regime": regime, "method_a": a_method, "method_b": b_method,
        "independent_layouts": len(values), "mean_gated_rate_difference": float(average[0]),
        "gated_difference_ci_lower": None if lower[0] is None else float(lower[0]),
        "gated_difference_ci_upper": None if upper[0] is None else float(upper[0]),
        "pass_rate_difference": float(average[1]),
        "pass_difference_ci_lower": None if lower[1] is None else float(lower[1]),
        "pass_difference_ci_upper": None if upper[1] is None else float(upper[1]),
        "bootstrap_resamples": resamples, "interpretation": "Exploratory percentile interval resampled by layout; not simultaneous confirmatory inference"}


def aggregate(helper, output, audits, info, plan, manifest_sha, anchor_sha, unchanged, executed, seconds):
    rows = [r for group in audits for r in group["rows"]]
    by_method = table(rows, ("variant", "method", "budget"))
    by_k = table(rows, ("n_public", "variant", "method", "budget"))
    by_regime = table(rows, ("regime", "variant", "method", "budget"))
    groups = defaultdict(dict)
    for row in rows:
        groups[(row["job_id"], row["replicate"], row["method"])][row["variant"]] = row
    pairs = []
    for _, group in sorted(groups.items()):
        a, b = group["legacy"], group["qos_bound"]
        pairs.append({"case_id": f"{a['job_id']}_c{a['case_index']:03d}", "layout_id": a["layout_id"],
            "n_public": a["n_public"], "replicate": a["replicate"], "method": a["method"], "budget": a["budget"],
            "cap_binding": b["mb_upper"] < a["mb_upper"], "legacy_passed": a["passed"], "bounded_passed": b["passed"],
            "pass_changed": a["passed"] != b["passed"], "legacy_gated_rate": a["gated_bob_rate"],
            "bounded_gated_rate": b["gated_bob_rate"], "gated_rate_change": b["gated_bob_rate"] - a["gated_bob_rate"],
            "allocation_max_abs_change": float(np.max(np.abs(np.asarray(a["allocation"]) - b["allocation"]))),
            "trajectory_changed": a["trajectory_sha256"] != b["trajectory_sha256"],
            "prediction_cap_applied": b["prediction_cap_applied"],
            "same_random_background": a["random_background_sha256"] == b["random_background_sha256"]})
    if any(p["trajectory_changed"] or p["allocation_max_abs_change"] != 0 for p in pairs if not p["cap_binding"]):
        raise ArithmeticError("Nonbinding-domain controls differ")
    if not all(p["same_random_background"] for p in pairs):
        raise ArithmeticError("Paired random backgrounds differ")
    contrasts = [bootstrap_contrast(rows, a, b, domain, regime, plan["bootstrap_seed"], plan["bootstrap_resamples"])
        for domain in DOMAINS for regime in ("all", "seen_k", "unseen_k")
        for a, b in (("gnn_short_pso", "random_short_pso"), ("mlp_short_pso", "random_short_pso"),
                     ("gnn_short_pso", "mlp_short_pso"))]
    for name, data in (("by_method.csv", by_method), ("by_k_method.csv", by_k), ("by_regime_method.csv", by_regime),
                       ("paired_domains.csv", pairs), ("method_contrasts.csv", contrasts)):
        helper.write_csv(output / name, data)
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    columns = sorted({key for row in flat for key in row})
    helper.write_csv(output / "run_results.csv", [{key: row.get(key) for key in columns} for row in flat])
    pso_rows = [r for r in rows if r["budget"]]
    summary = {"schema": SCHEMA, "completed": True, "mode": info["mode"], "preflight": info,
        "new_pso_runs": len(pso_rows), "direct_prediction_rows": len(rows) - len(pso_rows), "physical_rows": len(rows),
        "objective_evaluations": sum(r["objective_evaluations"] for r in rows),
        "pso_runs_executed_this_invocation": executed, "pso_runs_reused_from_cache": len(pso_rows) - executed,
        "domain_comparisons": len(pairs), "nonbinding_controls": sum(not p["cap_binding"] for p in pairs),
        "nonbinding_controls_identical": True, "same_29_normalized_random_particles": True,
        "physical_pass_changed_pairs": sum(p["pass_changed"] for p in pairs),
        "passes_gained": sum(not p["legacy_passed"] and p["bounded_passed"] for p in pairs),
        "passes_lost": sum(p["legacy_passed"] and not p["bounded_passed"] for p in pairs),
        "by_method": by_method, "by_regime_method": by_regime, "by_k_method": by_k,
        "method_contrasts": contrasts, "manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha,
        "original_files_verified_unchanged": unchanged, "fresh_development_layout_ids": sorted({r["layout_id"] for r in rows}),
        "new_training_runs": 0, "checkpoint_weights_changed": False, "normalizers_refit": False,
        "final_test_used": False, "hardware_caps_added": False, "seconds": seconds,
        "scope": f"Frozen-model development pilot on {info['layouts']} fresh layouts; not a replacement final benchmark or a global-optimality proof.",
        "audit_rule": "Common full-covariance Gamma plus empirical DEP/DKW and original QoS/outage point/confidence checks",
        "timing_scope": "CPU warm inference; passive PSO observer included; cold load/warm-up and audit excluded. One input bank charged per standalone case, not amortized across methods."}
    helper.write_json(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("preflight", "by_method", "by_regime_method", "by_k_method", "method_contrasts")}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--plan", type=Path, default=HERE / "hybrid_plan.json")
    parser.add_argument("--bounds-tools", type=Path)
    parser.add_argument("--covariance-tools", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    bounds, pilot, helper = dependencies(args.bounds_tools, args.covariance_tools)
    selected = "quick" if args.quick else "full"
    dev, runtime, archive, plan, modules, refs, models, cold, specs, reps, info = preflight(bounds, pilot, helper, args.development, args.plan, selected)
    if args.check:
        print(json.dumps({"ready": True, **info, "new_pso_runs": 0}, indent=2))
        return
    output = (args.output or Path("results/hybrid_bounds" + ("_quick" if args.quick else ""))).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (dev, runtime, HERE, Path(bounds.__file__).parent, Path(pilot.__file__).parent)):
        raise ValueError("Write outputs separately from original inputs and installed tool folders")
    before = helper.inventory(dev)
    identity = {"script_sha256": digest(__file__), "plan_sha256": digest(args.plan),
        "source_signature": info["code_and_input_signature"], "models_json_sha256": digest(dev / "models.json"),
        "bounds_text_sha256": text_digest(bounds.__file__), "pilot_text_sha256": text_digest(pilot.__file__),
        "helper_text_sha256": text_digest(helper.__file__), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "torch": modules["torch"].__version__}
    manifest = {"schema": SCHEMA, "mode": selected, "identity": identity,
        "preflight": {k: v for k, v in info.items() if k != "runtime_path"}, "cases": specs, "replicates": reps,
        "domains": list(DOMAINS), "methods": list(METHODS), "streams": plan["streams"],
        "checkpoint_sha256": {k: v["sha256"] for k, v in refs.items()},
        "inference_policy": "Original head bounds and input features; original selected delta; explicit output cap for qos_bound only",
        "initialization_policy": "29 identical normalized random particles; one model forecast replaces particle zero in hybrid methods",
        "all_searches_frozen_before_audit": True, "audit_uses_original_requirements": True,
        "new_training_runs": 0, "original_neural_heads_unchanged": True}
    if output.is_dir() and any(output.iterdir()) and not (output / "manifest.json").exists():
        raise ValueError("Output is a nonempty unrelated folder; choose a fresh output folder")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Output belongs to another code/plan/environment; use a new output folder")
    else:
        helper.write_json(path, manifest)
        helper.write_json(output / "cold_load.json", {"seconds": cold, "scope": "Checkpoint cold load only; excluded from warm allocation timing"})
    manifest_sha = digest(path)
    searches, executed, jobs = [], 0, jobs_for(plan)
    started = time.perf_counter()
    for i, spec in enumerate(specs, 1):
        result, cached = search_group(bounds, pilot, helper, dev, archive, plan, modules, refs, models, spec,
            jobs[spec["job_id"]], reps, output, manifest_sha)
        searches.append(result)
        executed += 0 if cached else sum(r["budget"] > 0 for r in result["rows"])
        print(f"Hybrid search group {i}/{len(specs)} cached={cached}", flush=True)
    anchor_sha = pilot.freeze_search(helper, output, specs, manifest_sha)
    print("All six-method proposals frozen. Opening fresh development audit banks.", flush=True)
    audits = []
    for i, spec in enumerate(specs, 1):
        result, cached = pilot.audit_group(helper, dev, archive, modules, spec, jobs[spec["job_id"]], searches[i-1],
            output, manifest_sha, anchor_sha, info["fresh_audit_stream"])
        audits.append(result)
        print(f"Hybrid audit group {i}/{len(specs)} cached={cached}", flush=True)
    pilot.verify_freeze(output, anchor_sha)
    if before != helper.inventory(dev):
        raise RuntimeError("An original development/checkpoint file changed")
    aggregate(helper, output, audits, info, plan, manifest_sha, anchor_sha, len(before), executed, time.perf_counter() - started)


if __name__ == "__main__":
    main()
