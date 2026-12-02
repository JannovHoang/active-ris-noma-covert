"""Paired PSO searches with baseline and full-covariance Gamma variance.

The saved development snapshot supplies the physics and PSO implementation.
All searches finish and are frozen before fresh audit fading is generated.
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

# Khong sinh bytecode trong source_snapshot cua thi nghiem cu.
sys.dont_write_bytecode = True
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
SCHEMA = "paired_covariance_pso_v1"
VARIANTS = ("baseline", "with_covariance")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def array_digest(value):
    # Doi ve little-endian de bam tensor nhat quan giua cac may.
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes()).hexdigest()


def load_helper():
    path = HERE / "audit_covariance.py"
    if not path.is_file():
        raise ValueError("Copy these files beside the existing audit_covariance.py")
    return importlib.import_module("audit_covariance")


def receipt_path(path):
    return Path(str(path) + ".receipt.json")


def committed(helper, path):
    path = Path(path)
    receipt = receipt_path(path)
    if not path.exists() and not receipt.exists():
        return None
    # Khong tu ghi de cache hong hoac JSON bi ngat giua chung.
    if not path.is_file() or not receipt.is_file() or read(receipt).get("sha256") != digest(path):
        raise ValueError(f"Incomplete or changed record: {path}. Use a new output folder.")
    return read(path)


def commit(helper, path, value):
    helper.write_json(path, value)
    helper.write_json(receipt_path(path), {"sha256": digest(path)})


def validate_archive(dev, archive):
    if archive.get("stage") != "development":
        raise ValueError("Only saved development data are permitted")
    # Bam dung source snapshot, khong dung ma live da duoc sua comment.
    for name, expected in archive["code_sha256"].items():
        path = dev / "source_snapshot" / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Original snapshot hash mismatch: {name}")


def settings_for(archive, budget, pso):
    swarm = archive["pso_settings"]["swarm_size"]
    if type(budget) is not int or budget < swarm or budget % swarm:
        raise ValueError("Budget must include initialization and be divisible by swarm size")
    # B=150 la 5 sweep; B=1800 la 60 sweep, deu gom lan khoi tao.
    return pso.PSOSettings(**dict(archive["pso_settings"], sweeps=budget // swarm))


def covariance_evaluator(core):
    """Copy the frozen evaluator in memory; add precisely one covariance term."""
    tree = ast.parse(Path(core.__file__).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MultiKObjective")
    method = deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate"))
    old = ast.parse("rho2 ** 2 * (ai ** 2 * self.xy_var[0] + b ** 2 * self.xy_var[1])", mode="eval").body
    new = ast.parse("rho2 ** 2 * (ai ** 2 * self.xy_var[0] + b ** 2 * self.xy_var[1] + 2 * ai * b * self.xy_covariance)", mode="eval").body

    class ReplaceVariance(ast.NodeTransformer):
        replacements = 0

        def visit_BinOp(self, node):
            if ast.dump(node) == ast.dump(old):
                self.replacements += 1
                return ast.copy_location(deepcopy(new), node)
            return self.generic_visit(node)

    transform = ReplaceVariance()
    method = transform.visit(method)
    if transform.replacements != 1:
        raise ValueError("Frozen objective is not the supported one-variance-expression implementation")
    # Ban sao trong RAM giu nguyen SINR, QoS, outage va quy tac phat cua ham goc.
    # Chi them 2*a_i*b*Cov(X,Y); khong ghi sua bat ky file source nao.
    copied = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = dict(vars(core))
    exec(compile(copied, "<full_covariance_objective>", "exec"), namespace)
    return namespace["evaluate"], ast.unparse(copied)


def make_objective(modules, c, layout, bank, order, qos_margin, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown variance convention")
    objective = modules["continuous"].MarginObjective(c, layout, bank, order, qos_margin)
    if variant == "with_covariance":
        x = np.abs(bank.h_tilde[:, -1]) ** 2
        y = np.abs(bank.g_scalar_tilde[:, -1]) ** 2
        # Tinh covariance mot lan moi bank; khong tinh lai trong tung particle.
        objective.xy_covariance = float(np.cov(x, y, ddof=c.get("moment_ddof", 1))[0, 1])
        objective.evaluate = modules["cov_evaluate"].__get__(objective, type(objective))
    return objective


def load_modules(helper, runtime):
    channels, continuous, dep, metrics = helper.original_modules(runtime)
    names = {"core": "multik_core", "pso": "pso", "stable": "stable_assessment"}
    modules = {"channels": channels, "continuous": continuous, "dep": dep, "metrics": metrics}
    for key, name in names.items():
        module = importlib.import_module("ris_noma." + name)
        if not Path(module.__file__).resolve().is_relative_to(runtime):
            raise ValueError("Imported an unfrozen runtime module")
        modules[key] = module
    modules["cov_evaluate"], modules["cov_source"] = covariance_evaluator(modules["core"])
    return modules


def preflight(helper, dev, config_path, mode):
    dev, runtime, _, info = helper.preflight(dev)
    archive = read(dev / "plan.json")
    validate_archive(dev, archive)
    config = read(config_path)
    if config.get("schema") != SCHEMA or digest(dev / "plan.json") != config["development_plan_sha256"]:
        raise ValueError("Pilot plan belongs to a different development experiment")
    if len(config["cases"]) != 16 or config["pso_seeds"] != [101, 202, 303] or config["budgets"] != [150, 1800]:
        raise ValueError("The declared paired pilot design changed; create a separately reviewed plan")
    lookup = {j["id"]: j for j in archive["jobs"]}
    for spec in config["cases"]:
        job = lookup[spec["job_id"]]
        case = next(x for x in job["cases"] if x["case_index"] == spec["case_index"])
        if job["n_public"] not in (2, 3, 4, 5) or job["split"] != "validation":
            raise ValueError("The pilot must stay within development K=2..5")
        if case != {k: spec[k] for k in ("case_index", "power_dbm", "xi")}:
            raise ValueError("A selected input case changed")
        # Receipt search duoc kiem tra de doi chieu replay baseline ve sau.
        search = committed(helper, dev / "search" / (job["id"] + ".json"))
        if search is None or search["job"] != job:
            raise ValueError("Missing original search receipt/job")
    selected = config["cases"] if mode == "full" else config["cases"][:4]
    seeds = config["pso_seeds"] if mode == "full" else config["pso_seeds"][:1]
    budgets = config["budgets"] if mode == "full" else config["budgets"][:1]
    stream = config["fresh_audit_streams"][mode]
    if stream in (10701, 10702, 10703) or config["fresh_audit_streams"]["quick"] == config["fresh_audit_streams"]["full"]:
        raise ValueError("Pilot audit streams must be fresh and mode-specific")
    runs = len(selected) * len(seeds) * len(budgets) * len(VARIANTS)
    if len({s["job_id"] for s in selected}) != len(selected):
        raise ValueError("Use exactly one declared operating case per pilot bank")
    pool = archive["certificate_pool_size"]
    if len(seeds) * len(budgets) * 2 > pool:
        raise ValueError("Candidate family exceeds the inherited statistical pool")
    # Danh sach case chi phu thuoc input P_tot/xi, khong dua vao ket qua audit.
    return dev, runtime, archive, config, lookup, selected, seeds, budgets, {
        **info, "mode": mode, "cases": len(selected), "layouts": len({s["layout_id"] for s in selected}),
        "planned_pso_runs": runs, "planned_objective_evaluations": len(selected) * len(seeds) * 2 * sum(budgets),
        "search_samples": archive["settings"]["search_samples"], "audit_samples": archive["settings"]["audit_samples"],
        "fresh_audit_stream": stream, "final_test_used": False, "new_training_runs": 0,
    }


def generate_bank(dev, archive, modules, job, samples, entropy):
    source = read(dev / "inputs/physics.json")
    dataset = read(dev / "inputs/dataset.json")
    geometry = read(dev / "inputs/stage_plan.json")["geometry_spec"]
    c, layout, metadata = modules["continuous"].geometry_from(geometry, source, dataset, job, samples)
    bank = modules["channels"].build_bank(c, layout, np.random.default_rng(np.random.SeedSequence(entropy)))
    return c, layout, bank, metadata


def run_one(modules, objective, xi, settings, entropy):
    pso = modules["pso"]
    n, dimensions = settings.swarm_size, objective.k + 1
    personal_positions = np.zeros((n, dimensions))
    personal_outcomes = [None] * n
    best, best_position = None, None
    positions_in_sweep, trace = [], []
    count = 0
    trajectory = hashlib.sha256()

    def evaluate(z):
        nonlocal count, best, best_position
        outcome = objective.evaluate(z, xi)
        i = count % n
        trajectory.update(np.asarray(z, dtype="<f8").tobytes())
        positions_in_sweep.append(z.copy())
        # Bo quan sat chi ghi nhan; khong thay doi RNG hay trang thai optimizer.
        if pso.better(outcome, personal_outcomes[i]):
            personal_outcomes[i] = outcome
            personal_positions[i] = z
        count += 1
        if count % n == 0:
            for j, incumbent in enumerate(personal_outcomes):
                if pso.better(incumbent, best):
                    best, best_position = incumbent, personal_positions[j].copy()
            trace.append({"sweep": count // n, "positions_sha256": array_digest(positions_in_sweep),
                          "pbest_positions_sha256": array_digest(personal_positions),
                          "gbest_position_sha256": array_digest(best_position),
                          "gbest_score": best.score, "gbest_violation": best.violation,
                          "gbest_feasible": best.feasible})
            positions_in_sweep.clear()
        return outcome

    started = time.perf_counter()
    result = pso.optimize(evaluate, dimensions, settings,
                          np.random.default_rng(np.random.SeedSequence(entropy)))
    seconds = time.perf_counter() - started
    if count != n * settings.sweeps or result.evaluations != count:
        raise ArithmeticError("Actual PSO budget differs from the paired plan")
    if not np.array_equal(result.position, best_position):
        raise ArithmeticError("The passive pbest/gbest observer differs from original PSO")
    for history, observed in zip(result.history, trace):
        if history["gbest_score"] != observed["gbest_score"] or history["gbest_violation"] != observed["gbest_violation"]:
            raise ArithmeticError("Observer/history mismatch")
    return result, trace, trajectory.hexdigest(), seconds


def row_id(spec, seed, budget, variant):
    return f"{spec['job_id']}_c{spec['case_index']:03d}_s{seed}_b{budget}_{variant}"


def search_group(helper, dev, archive, modules, spec, job, seeds, budgets, output, manifest_sha):
    path = output / "search" / (job["id"] + ".json")
    saved = committed(helper, path)
    if saved is not None:
        if saved["manifest_sha256"] != manifest_sha:
            raise ValueError("Search cache belongs to another manifest")
        return saved, True
    if (output / "allocations_frozen.json").exists():
        raise ValueError("Cannot regenerate searches after audit has been authorized")
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    search_entropy = [root_seed, job["layout_id"], job["n_public"], 10701]
    c, layout, bank, _ = generate_bank(dev, archive, modules, job, archive["settings"]["search_samples"], search_entropy)
    original = committed(helper, dev / "search" / (job["id"] + ".json"))
    if original["metadata"]["bank_entropy"] != search_entropy:
        raise ValueError("Search random stream differs from archived 7h")
    if not np.allclose(layout.receiver_xy, original["metadata"]["receiver_xy"], rtol=0, atol=1e-12):
        raise ValueError("Geometry did not reproduce the original development layout")
    order = modules["channels"].public_order(bank)
    radio = dict(c, total_dbm=spec["power_dbm"])
    objectives = {v: make_objective(modules, radio, layout, bank, order,
                   archive["settings"]["search_qos_margin"], v) for v in VARIANTS}
    rows = []
    for seed in seeds:
        for budget in budgets:
            settings = settings_for(archive, budget, modules["pso"])
            entropy = [root_seed, job["layout_id"], job["n_public"], 10703, seed, spec["case_index"]]
            # Doi thu tu luan phien de giam lech thoi gian do thu tu chay.
            choices = VARIANTS if (seed + budget + spec["case_index"]) % 2 else VARIANTS[::-1]
            paired = []
            for variant in choices:
                result, trace, trajectory, seconds = run_one(modules, objectives[variant],
                    spec["xi"] + archive["settings"]["search_dep_margin"], settings, entropy)
                mb, public, split = modules["core"].decode_allocation(result.position, job["n_public"], radio["bounds"])
                allocation, _ = modules["core"].original_allocation(mb, public, split, order, radio["bounds"])
                row = {**spec, "id": row_id(spec, seed, budget, variant), "variant": variant,
                       "pso_seed": seed, "budget": budget, "objective_evaluations": result.evaluations,
                       "pso_entropy": entropy, "order": order.tolist(), "allocation": allocation.tolist(),
                       "position": result.position.tolist(), "search_feasible": result.outcome.feasible,
                       "search_rate": result.outcome.score, "search_violation": result.outcome.violation,
                       "search_dep_gamma": result.outcome.metrics["dep_min"], "history": result.history,
                       "trace": trace, "trajectory_sha256": trajectory, "pso_seconds_with_observer": seconds,
                       "archive_replay_allocation_max_abs_error": None}
                if variant == "baseline":
                    method = "full_pso" if budget == archive["settings"]["full_budget"] else "random_short_pso"
                    ref = next(r for r in original["rows"] if r["case_index"] == spec["case_index"]
                               and r["pso_seed"] == seed and r["method"] == method and r["budget"] == budget)
                    error = float(np.max(np.abs(allocation - ref["allocation"])))
                    row["archive_replay_allocation_max_abs_error"] = error
                    # Sai so so hoc duoc ghi ro; khong sua nghiem de ep khop ban cu.
                    if error > 1e-8 or abs(result.outcome.score - ref["search_rate"]) > 1e-8:
                        raise ValueError(f"Baseline PSO replay differs from archive: {row['id']}, allocation error={error}")
                paired.append(row)
                print(f"PSO search: {row['id']} evaluations={result.evaluations}", flush=True)
            if paired[0]["trace"][0]["positions_sha256"] != paired[1]["trace"][0]["positions_sha256"]:
                raise ArithmeticError("The two variance conventions did not start from the same swarm")
            rows.extend(paired)
    value = {"manifest_sha256": manifest_sha, "search_entropy": search_entropy, "rows": rows}
    commit(helper, path, value)
    del bank, objectives
    gc.collect()
    return value, False


def freeze_search(helper, output, groups, manifest_sha):
    files = {}
    for group in groups:
        path = output / "search" / (group["job_id"] + ".json")
        for item in (path, receipt_path(path)):
            files[item.relative_to(output).as_posix()] = digest(item)
    value = {"manifest_sha256": manifest_sha, "sha256": files,
             "policy": "All new PSO outputs frozen before any fresh pilot audit bank; no repair or fallback"}
    path = output / "allocations_frozen.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("Frozen PSO proposals changed")
    else:
        helper.write_json(path, value)
    return digest(path)


def verify_freeze(output, anchor_sha):
    path = output / "allocations_frozen.json"
    if digest(path) != anchor_sha:
        raise ValueError("Allocation anchor changed")
    for name, expected in read(path)["sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"A frozen proposal changed: {name}")


def gamma_pair(modules, c, layout, moments, allocation):
    mx, my, vx, vy, covariance = moments
    mb, split = allocation[0], allocation[-1]
    budget = modules["metrics"].power_budget(c, layout.loss_ar, split)
    rho2, pa = budget["rho2"], budget["pa_w"]
    a1 = (1 + c["kappa"] ** 2) * pa / (layout.loss_ar * layout.loss_ru[-1])
    b = float(modules["metrics"].dbm_to_w(c["noise_dbm"]["ris"])) / layout.loss_ru[-1]
    old, full = [], []
    for a in ((1 - mb) * a1, a1):
        mean = float(rho2 * (a * mx + b * my))
        baseline = float(rho2 ** 2 * (a * a * vx + b * b * vy))
        variance = float(baseline + 2 * rho2 ** 2 * a * b * covariance)
        if variance <= 0:
            raise ArithmeticError("Full paired variance must be positive")
        old.append(modules["dep"].fit_gamma(mean, baseline))
        full.append(modules["dep"].fit_gamma(mean, variance))
    return modules["dep"].minimize_gamma_dep(*old)["dep_min"], modules["dep"].minimize_gamma_dep(*full)["dep_min"]


def audit_group(helper, dev, archive, modules, spec, job, search, output, manifest_sha, anchor_sha, stream):
    verify_freeze(output, anchor_sha)
    path = output / "audit" / (job["id"] + ".json")
    saved = committed(helper, path)
    if saved is not None:
        if saved["manifest_sha256"] != manifest_sha or saved["allocations_sha256"] != anchor_sha:
            raise ValueError("Audit cache has another manifest or frozen allocation family")
        return saved, True
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    entropy = [root_seed, job["layout_id"], job["n_public"], stream]
    c, layout, bank, _ = generate_bank(dev, archive, modules, job, archive["settings"]["audit_samples"], entropy)
    radio = dict(c, total_dbm=spec["power_dbm"])
    x, y = np.abs(bank.h_tilde[:, -1]) ** 2, np.abs(bank.g_scalar_tilde[:, -1]) ** 2
    ddof = c.get("moment_ddof", 1)
    moments = (x.mean(), y.mean(), x.var(ddof=ddof), y.var(ddof=ddof), float(np.cov(x, y, ddof=ddof)[0, 1]))
    memo, rows = {}, []
    for row in search["rows"]:
        key = tuple(row["allocation"])
        if key not in memo:
            raw = modules["stable"].raw_assessment(radio, layout, bank, np.asarray(row["order"], int),
                row["allocation"], archive["certificate_pool_size"], archive["certificate_alpha_per_group"])
            old, full = gamma_pair(modules, radio, layout, moments, row["allocation"])
            if abs(old - raw["dep_gamma"]) > 5e-10:
                raise ArithmeticError("Cached and full physical Gamma evaluators disagree")
            memo[key] = {**raw, "dep_gamma_baseline": old, "dep_gamma_with_covariance": full}
        raw = memo[key]
        non_dep = all(raw["point_checks_without_dep"].values()) and all(raw["bound_checks_without_dep"].values())
        empirical_ok = bool(non_dep and raw["dep_lower"] >= row["xi"])
        old_ok = bool(empirical_ok and raw["dep_gamma_baseline"] >= row["xi"])
        full_ok = bool(empirical_ok and raw["dep_gamma_with_covariance"] >= row["xi"])
        # Cung mot bo cham cho ca hai: Gamma day du + empirical/DKW + QoS/outage.
        # Luu ca bo cham cu de thay rieng tac dong cua quy uoc Gamma khi audit.
        rows.append({**{k: v for k, v in row.items() if k not in ("history", "trace")}, **raw,
                     "passed": full_ok, "passed_original_checker": old_ok,
                     "passed_empirical_bounds": empirical_ok,
                     "gated_bob_rate": raw["bob_rate"] if full_ok else 0.0})
    result = {"manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha,
              "fresh_audit_entropy": entropy, "fresh_audit_samples": archive["settings"]["audit_samples"],
              "unique_allocations_assessed": len(memo), "rows": rows}
    commit(helper, path, result)
    del bank, x, y, memo
    gc.collect()
    return result, False


def first_changed(a, b, field):
    return next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x[field] != y[field]), None)


def summarize(helper, output, searches, audits, info, manifest_sha, anchor_sha, unchanged, elapsed, executed):
    rows = [r for group in audits for r in group["rows"]]
    lookup = {r["id"]: r for group in searches for r in group["rows"]}
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["variant"], row["budget"])].append(row)
    by_variant = []
    for (variant, budget), rr in sorted(grouped.items()):
        accepted = [r["bob_rate"] for r in rr if r["passed"]]
        by_variant.append({"variant": variant, "budget": budget, "runs": len(rr),
            "passed": sum(r["passed"] for r in rr), "pass_rate": float(np.mean([r["passed"] for r in rr])),
            "mean_gated_bob_rate": float(np.mean([r["gated_bob_rate"] for r in rr])),
            "mean_rate_passed": float(np.mean(accepted)) if accepted else None,
            "mean_pso_seconds_with_observer": float(np.mean([r["pso_seconds_with_observer"] for r in rr]))})
    pairs = []
    by_pair = defaultdict(dict)
    for row in rows:
        by_pair[(row["job_id"], row["case_index"], row["pso_seed"], row["budget"])][row["variant"]] = row
    for _, pair in sorted(by_pair.items()):
        a, b = pair["baseline"], pair["with_covariance"]
        ta, tb = lookup[a["id"]]["trace"], lookup[b["id"]]["trace"]
        delta = float(np.max(np.abs(np.asarray(a["allocation"]) - b["allocation"])))
        pairs.append({"case_id": f"{a['job_id']}_c{a['case_index']:03d}", "layout_id": a["layout_id"],
            "n_public": a["n_public"], "pso_seed": a["pso_seed"], "budget": a["budget"],
            "same_initial_swarm": ta[0]["positions_sha256"] == tb[0]["positions_sha256"],
            "first_trajectory_changed_sweep": first_changed(ta, tb, "positions_sha256"),
            "first_pbest_changed_sweep": first_changed(ta, tb, "pbest_positions_sha256"),
            "first_gbest_changed_sweep": first_changed(ta, tb, "gbest_position_sha256"),
            "trajectory_changed": a["trajectory_sha256"] != b["trajectory_sha256"],
            "allocation_max_abs_change": delta, "allocation_changed_above_1e_10": delta > 1e-10,
            "baseline_passed": a["passed"], "with_covariance_passed": b["passed"],
            "pass_changed": a["passed"] != b["passed"],
            "baseline_bob_rate": a["bob_rate"], "with_covariance_bob_rate": b["bob_rate"],
            "bob_rate_change": b["bob_rate"] - a["bob_rate"],
            "gated_bob_rate_change": b["gated_bob_rate"] - a["gated_bob_rate"],
            "baseline_dep_lower": a["dep_lower"], "with_covariance_dep_lower": b["dep_lower"]})
    helper.write_csv(output / "by_variant_budget.csv", by_variant)
    helper.write_csv(output / "paired_results.csv", pairs)
    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]
    helper.write_csv(output / "run_results.csv", flat)
    summary = {"schema": SCHEMA, "completed": True, "mode": info["mode"], "preflight": info,
        "new_pso_runs": len(rows), "new_training_runs": 0, "objective_evaluations": sum(r["objective_evaluations"] for r in rows),
        "pso_runs_executed_this_invocation": executed, "pso_runs_reused_from_cache": len(rows) - executed,
        "paired_comparisons": len(pairs), "same_initial_swarm_all_pairs": all(p["same_initial_swarm"] for p in pairs),
        "trajectory_changed_pairs": sum(p["trajectory_changed"] for p in pairs),
        "allocation_changed_pairs_above_1e_10": sum(p["allocation_changed_above_1e_10"] for p in pairs),
        "physical_pass_changed_pairs": sum(p["pass_changed"] for p in pairs),
        "audit_checker_changed_rows": sum(r["passed"] != r["passed_original_checker"] for r in rows),
        "max_allocation_change": max(p["allocation_max_abs_change"] for p in pairs),
        "max_abs_bob_rate_change": max(abs(p["bob_rate_change"]) for p in pairs),
        "max_abs_gated_bob_rate_change": max(abs(p["gated_bob_rate_change"]) for p in pairs),
        "max_archived_baseline_replay_allocation_error": max(r["archive_replay_allocation_max_abs_error"] for r in rows if r["variant"] == "baseline"),
        "by_variant_budget": by_variant, "manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha,
        "original_files_verified_unchanged": unchanged, "fresh_pilot_audit": True, "final_test_used": False,
        "seconds": elapsed,
        "audit_rule": "Common full-covariance Gamma plus empirical DEP/DKW and the unchanged QoS/outage point and confidence checks",
        "scope": "Development pilot, not the final six-method benchmark; paired seeds and K share layouts. No global optimum, equivalence or generalization proof.",
        "timing_scope": "PSO plus passive trace observer, excludes bank generation and audit; do not treat as deployment latency."}
    helper.write_json(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("preflight", "by_variant_budget")}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--plan", type=Path, default=HERE / "pso_plan.json")
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--full", action="store_true")
    args = parser.parse_args()
    helper = load_helper()
    mode = "quick" if args.quick else "full"
    dev, runtime, archive, config, lookup, selected, seeds, budgets, info = preflight(helper, args.development, args.plan, mode)
    if args.check:
        print(json.dumps({"ready": True, **info, "new_pso_runs": 0, "selected_cases": selected}, indent=2))
        return
    output = (args.output or Path("results/pso_covariance" + ("_quick" if args.quick else ""))).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (dev, runtime)):
        raise ValueError("Output must be separate from original development and its snapshot")
    before = helper.inventory(dev)
    modules = load_modules(helper, runtime)
    helper_path = Path(helper.__file__)
    # Khoa cache theo ma, cau hinh va phien ban so hoc; khong tron quick/full.
    identity = {"schema": SCHEMA, "mode": mode, "script_sha256": digest(__file__),
                "helper_text_sha256": hashlib.sha256(helper_path.read_text(encoding="utf-8-sig").encode()).hexdigest(),
                "pilot_plan_sha256": digest(args.plan), "source_signature": info["code_and_input_signature"],
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    manifest = {"identity": identity, "selected_cases": selected, "seeds": seeds, "budgets": budgets,
                "preflight": {k: v for k, v in info.items() if k != "runtime_path"},
                "audit_stream": info["fresh_audit_stream"], "baseline_source": "unchanged frozen MultiKObjective.evaluate",
                "covariance_evaluator_source": modules["cov_source"],
                "global_freeze_before_audit": True, "new_bounds_or_rf_caps": False}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError("Output contains another plan/code/environment. Choose a new output folder.")
    else:
        helper.write_json(manifest_path, manifest)
    manifest_sha = digest(manifest_path)
    started = time.perf_counter()
    searches, executed = [], 0
    for i, spec in enumerate(selected, 1):
        record, cached = search_group(helper, dev, archive, modules, spec, lookup[spec["job_id"]], seeds, budgets, output, manifest_sha)
        searches.append(record)
        executed += 0 if cached else len(record["rows"])
        print(f"Search group {i}/{len(selected)} cached={cached}", flush=True)
    anchor_sha = freeze_search(helper, output, selected, manifest_sha)
    print("All PSO allocations frozen. Opening fresh pilot audit banks.", flush=True)
    audits = []
    for i, spec in enumerate(selected, 1):
        record, cached = audit_group(helper, dev, archive, modules, spec, lookup[spec["job_id"]], searches[i-1],
            output, manifest_sha, anchor_sha, info["fresh_audit_stream"])
        audits.append(record)
        print(f"Audit group {i}/{len(selected)} cached={cached}", flush=True)
    verify_freeze(output, anchor_sha)
    if before != helper.inventory(dev):
        raise RuntimeError("Original development files changed during the pilot; do not accept this run")
    summarize(helper, output, searches, audits, info, manifest_sha, anchor_sha, len(before), time.perf_counter()-started, executed)


if __name__ == "__main__":
    main()
