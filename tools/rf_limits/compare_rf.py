"""Paired PSO pilot with exact mean-RF/gain limits on fresh development layouts.

Both search variants use full-covariance Gamma and the public-QoS Bob cap.
One common audit checks communication statistics AND the declared RF profile.
No training, checkpoint changes, final-test access, clipping or audit fallback.
"""
from __future__ import annotations

import argparse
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

# Khong ghi cache Python vao snapshot va cac cong cu da hoan tat.
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
SCHEMA = "mean_rf_pso_pilot_v1"
VARIANTS = ("base", "rf_limited")
NUMERICAL_RTOL = 1e-12


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_digest(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8-sig").encode()).hexdigest()


def dependencies(bounds_path=None, covariance_path=None):
    path = Path(bounds_path).resolve() if bounds_path else HERE.parent / "power_bounds"
    if not (path / "compare_bounds.py").is_file():
        raise ValueError(f"Missing {path / 'compare_bounds.py'}; keep power_bounds beside rf_limits")
    sys.path.insert(0, str(path))
    bounds = importlib.import_module("compare_bounds")
    if Path(bounds.__file__).resolve().parent != path:
        raise ValueError("compare_bounds was imported from another folder")
    pilot, helper = bounds.load_pilot(covariance_path)
    return bounds, pilot, helper


def rf_state(c, layout, metrics):
    # P0 giu nguyen dinh nghia danh dinh cu; khong goi no la cong suat DC.
    p0 = float(metrics.dbm_to_w(c["total_dbm"]) - c["n_ris"] * sum(c["circuit_w"].values()))
    v = {"p0_w": p0, "kappa2": float(c["kappa"] ** 2), "n": int(c["n_ris"]),
         "loss_ar": float(layout.loss_ar), "noise_r_w": float(metrics.dbm_to_w(c["noise_dbm"]["ris"]))}
    if p0 <= 0 or min(v["n"], v["loss_ar"], v["noise_r_w"]) <= 0:
        raise ValueError("Positive nominal budget, element count, path loss and RIS noise are required")
    return v


def rf_values(v, s):
    if not np.isfinite(s) or not 0 <= s <= 1:
        raise ValueError("RF calculation requires s in [0,1]")
    pa, pr = (1 - s) * v["p0_w"], s * v["p0_w"]
    rho2 = pr / (v["n"] * (pa / v["loss_ar"] + v["noise_r_w"]))
    # Day la tong mean RF o H1, gom distortion; khong phai peak hay DC.
    ar = (1 + v["kappa2"]) * pa
    rr = rho2 * v["n"] * ((1 + v["kappa2"]) * pa / v["loss_ar"] + v["noise_r_w"])
    return {"pa_nominal_w": pa, "pr_nominal_w": pr, "alice_mean_rf_w": ar,
            "ris_mean_rf_w": rr, "rho2": float(rho2), "rho": float(np.sqrt(rho2))}


def validate_profile(profile):
    for name in ("alice_mean_rf_max_w", "ris_mean_rf_max_w", "element_power_gain_max"):
        if not np.isfinite(profile[name]) or profile[name] <= 0:
            raise ValueError("RF/gain caps must be positive and finite")


def rf_interval(v, old_interval, profile):
    validate_profile(profile)
    lo, hi = map(float, old_interval)
    if not 0 < lo < hi < 1:
        raise ValueError("The inherited s interval must have positive width inside (0,1)")
    # R_RIS(s) tang tren mien nay neu can dao ham duoi day duong.
    # Can nay dung AB/(A(1-s)+B)^2 <= 1/[4(1-s)], khong gia su SNR vo han.
    derivative_lower = 1 - v["kappa2"] * hi / (4 * (1 - hi))
    if derivative_lower <= 0:
        raise ValueError("Monotonicity certificate fails; this profile needs a union-of-intervals solver")
    p0, loss, noise, n = v["p0_w"], v["loss_ar"], v["noise_r_w"], v["n"]
    gain = profile["element_power_gain_max"]
    alice_lower = 1 - profile["alice_mean_rf_max_w"] / ((1 + v["kappa2"]) * p0)
    gain_upper = gain * n * (p0 + loss * noise) / (p0 * (loss + gain * n))
    ris_cap = profile["ris_mean_rf_max_w"]
    if rf_values(v, hi)["ris_mean_rf_w"] <= ris_cap:
        ris_upper = hi
        ris_active = False
    else:
        # Giai dung mean RF, thay vi ep can du (1+kappa^2)*P_r <= cap.
        ris_upper = float(brentq(lambda s: rf_values(v, s)["ris_mean_rf_w"] - ris_cap,
                               0., hi, xtol=5e-15, rtol=4 * np.finfo(float).eps))
        ris_active = True
    lower, upper = max(lo, alice_lower), min(hi, gain_upper, ris_upper)
    status = "positive_width" if upper > lower else ("singleton" if upper == lower else "empty")
    return {"s_lower": lower, "s_upper": upper, "status": status, "nonempty": upper >= lower,
            "pso_usable": upper > lower, "alice_lower": alice_lower, "gain_upper": gain_upper,
            "ris_upper": ris_upper, "ris_cap_active_on_legacy_interval": ris_active,
            "conservative_ris_upper": ris_cap / ((1 + v["kappa2"]) * p0),
            "ris_derivative_lower_over_p0": derivative_lower,
            "upper_binding": min((hi, "legacy"), (gain_upper, "gain"), (ris_upper, "ris_rf"))[1]}


def rf_checks(v, s, profile):
    powers = rf_values(v, float(s))
    # 1e-12 chi dung sai so hoc; khong phai bien du phong ky thuat.
    checks = {"alice_rf": powers["alice_mean_rf_w"] <= profile["alice_mean_rf_max_w"] * (1 + NUMERICAL_RTOL),
              "ris_rf": powers["ris_mean_rf_w"] <= profile["ris_mean_rf_max_w"] * (1 + NUMERICAL_RTOL),
              "gain": powers["rho2"] <= profile["element_power_gain_max"] * (1 + NUMERICAL_RTOL)}
    return powers, checks


def jobs_for(plan):
    return {s["job_id"]: {"id": s["job_id"], "layout_id": s["layout_id"],
            "n_public": s["n_public"], "split": "validation", "regime": "fresh_development"} for s in plan["cases"]}


def preflight(bounds, pilot, helper, development, plan_path, mode):
    dev, runtime, _, original = helper.preflight(development)
    archive, plan = read(dev / "plan.json"), read(plan_path)
    pilot.validate_archive(dev, archive)
    expected = {"compare_bounds": text_digest(bounds.__file__), "compare_pso": text_digest(pilot.__file__),
                "audit_covariance": text_digest(helper.__file__)}
    if plan.get("schema") != SCHEMA or plan["dependency_text_sha256"] != expected:
        raise ValueError("Plan or earlier tool version differs from the declared RF pilot")
    if plan["development_plan_sha256"] != digest(dev / "plan.json"):
        raise ValueError("This is not the authenticated step7h development experiment")
    if plan["variants"] != list(VARIANTS) or plan["seeds"] != [101, 202, 303] or plan["budgets"] != [150, 1800]:
        raise ValueError("The declared paired comparison changed")
    if plan["public_counts"] != [2, 3, 4, 5, 6] or len(plan["cases"]) != 40:
        raise ValueError("Use the declared forty cases on eight fresh layouts")
    if plan["profile"] != {"profile_id": "research_mean_rf_10w_1w_gain30db", "alice_mean_rf_max_w": 10.,
                           "ris_mean_rf_max_w": 1., "element_power_gain_max": 1000.}:
        raise ValueError("Changing the RF profile requires a separately declared study")
    if archive["settings"]["search_samples"] != 10000 or archive["settings"]["audit_samples"] != 100000:
        raise ValueError("The declared search/audit sample sizes changed")
    geometry = read(dev / "inputs/stage_plan.json")["geometry_spec"]
    dataset = read(dev / "inputs/dataset.json")
    old_ids = {j["layout_id"] for j in archive["jobs"]} | set(archive.get("test_layout_ids", []))
    for ids in dataset.get("config", {}).get("splits", {}).values():
        old_ids.update(ids)
    old_ids.update(range(8100, 8104)); old_ids.update(range(8200, 8212))
    by_layout = defaultdict(list)
    for spec in plan["cases"]:
        by_layout[spec["layout_id"]].append(spec)
    if sorted(by_layout) != list(range(8300, 8308)) or sorted(by_layout) != plan["layout_ids"]:
        raise ValueError("Unexpected pilot layout IDs")
    modules = pilot.load_modules(helper, runtime)
    root = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    for lid, specs in by_layout.items():
        if lid in old_ids or sorted(s["n_public"] for s in specs) != plan["public_counts"]:
            raise ValueError("Layout overlap or incorrect user counts")
        schedule = modules["continuous"].parameter_cases(geometry["config"], root, lid)
        rule = plan["selection_rules"][str(lid)]
        field = "xi" if "xi" in rule else "power_dbm"
        selected = sorted(schedule, key=lambda x: (x[field], x["case_index"]), reverse=rule.startswith("max"))[0]
        for spec in specs:
            if any(spec[k] != selected[k] for k in ("case_index", "power_dbm", "xi")):
                raise ValueError("Input-only case selection rule does not reproduce")
    if len(set(plan["streams"].values())) != len(plan["streams"]) or min(plan["streams"].values()) < 11000:
        raise ValueError("Use distinct fresh bank/PSO streams")
    specs = plan["cases"] if mode == "full" else plan["cases"][:5]
    seeds = plan["seeds"] if mode == "full" else plan["seeds"][:1]
    budgets = plan["budgets"] if mode == "full" else plan["budgets"][:1]
    if len(seeds) * len(budgets) * 2 > archive["certificate_pool_size"] or len(specs) > archive["certificate_groups_upper_bound"]:
        raise ValueError("Pilot exceeds the inherited simultaneous-certificate allocation")
    info = {**original, "mode": mode, "cases": len(specs), "layouts": len({s["layout_id"] for s in specs}),
            "public_counts": plan["public_counts"], "planned_pso_runs": len(specs) * len(seeds) * len(budgets) * 2,
            "planned_objective_evaluations": len(specs) * len(seeds) * sum(budgets) * 2,
            "audit_rows": len(specs) * len(seeds) * len(budgets) * 2,
            "search_samples": 10000, "audit_samples": 100000, "fresh_audit_stream": plan["streams"]["audit_" + mode],
            "new_training_runs": 0, "final_test_used": False, "rf_profile": plan["profile"]}
    return dev, runtime, archive, plan, modules, specs, seeds, budgets, info


class ObservedObjective:
    def __init__(self, base, state, profile, constrained, swarm):
        self.base, self.k, self.state, self.profile = base, base.k, state, profile
        self.constrained, self.swarm = constrained, swarm
        self.calls, self.rf_violations, self.first_feasible = 0, 0, None
        self.initial_allocations = []

    def evaluate(self, z, xi):
        outcome = self.base.evaluate(z, xi)
        self.calls += 1
        a = outcome.metrics["allocation_sic_order"]
        _, flags = rf_checks(self.state, a["s"], self.profile)
        ok = all(flags.values())
        self.rf_violations += int(not ok)
        if self.constrained and not ok:
            raise ArithmeticError("RF interval decoder produced an RF/gain violation")
        if self.calls <= self.swarm:
            self.initial_allocations.append([a["mb"], *a["public"], a["s"]])
        if outcome.feasible and self.first_feasible is None:
            self.first_feasible = self.calls
        # Chi quan sat; khong them penalty vao objective hay doi RNG cua PSO.
        return outcome


def search_group(bounds, pilot, helper, dev, archive, plan, modules, spec, job, seeds, budgets, output, manifest_sha):
    path = output / "search" / (job["id"] + ".json")
    saved = pilot.committed(helper, path)
    if saved is not None:
        if saved["manifest_sha256"] != manifest_sha:
            raise ValueError("Search cache has a different manifest")
        return saved, True
    if (output / "allocations_frozen.json").exists():
        raise ValueError("Search cannot be repeated after opening the pilot audit")
    root = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    entropy = [root, spec["layout_id"], spec["n_public"], plan["streams"]["search"]]
    c, layout, bank, geometry = pilot.generate_bank(dev, archive, modules, job, 10000, entropy)
    order = modules["channels"].public_order(bank)
    radio = dict(c, total_dbm=spec["power_dbm"])
    state = rf_state(radio, layout, modules["metrics"])
    interval = rf_interval(state, radio["bounds"]["s"], plan["profile"])
    if not interval["pso_usable"]:
        # Singleton khong phai mien rong, nhung decoder goc can do rong duong.
        raise ValueError(f"RF domain is {interval['status']} for {job['id']}; no caps are relaxed")
    cfg, cap = bounds.domain_config(radio, "qos_bound", archive["settings"]["search_qos_margin"])
    configs = {"base": cfg, "rf_limited": deepcopy(cfg)}
    configs["rf_limited"]["bounds"]["s"] = [interval["s_lower"], interval["s_upper"]]
    rows = []
    for seed in seeds:
        for budget in budgets:
            settings = pilot.settings_for(archive, budget, modules["pso"])
            pso_entropy = [root, spec["layout_id"], spec["n_public"], plan["streams"]["pso"], seed, spec["case_index"]]
            paired = {}
            # Doi thu tu chay luan phien, khong doi entropy hay phan bo dau vao.
            choices = VARIANTS if (seed + budget + spec["layout_id"]) % 2 else VARIANTS[::-1]
            for variant in choices:
                base = pilot.make_objective(modules, configs[variant], layout, bank, order,
                                             archive["settings"]["search_qos_margin"], "with_covariance")
                observed = ObservedObjective(base, state, plan["profile"], variant == "rf_limited", settings.swarm_size)
                result, trace, trajectory, seconds = pilot.run_one(modules, observed,
                    spec["xi"] + archive["settings"]["search_dep_margin"], settings, pso_entropy)
                if observed.calls != budget:
                    raise ArithmeticError("Objective budget does not match the declared budget")
                mb, public, s = modules["core"].decode_allocation(result.position, spec["n_public"], configs[variant]["bounds"])
                allocation, _ = modules["core"].original_allocation(mb, public, s, order, configs[variant]["bounds"])
                row = {**spec, "variant": variant, "pso_seed": seed, "budget": budget,
                    "id": f"{job['id']}_s{seed}_b{budget}_{variant}", "order": order.tolist(),
                    "allocation": allocation.tolist(), "position": result.position.tolist(),
                    "pso_entropy": pso_entropy, "objective_evaluations": result.evaluations,
                    "feasible_evaluations": result.feasible_evaluations,
                    "evaluations_until_first_feasible": observed.first_feasible,
                    "rf_violating_evaluations": observed.rf_violations,
                    "search_feasible_communication": result.outcome.feasible, "search_rate": result.outcome.score,
                    "search_dep_gamma": result.outcome.metrics["dep_min"], "search_violation": result.outcome.violation,
                    "search_layout_eligible": base.layout_eligible,
                    "initial_normalized_swarm_sha256": trace[0]["positions_sha256"],
                    "initial_physical_swarm_sha256": pilot.array_digest(observed.initial_allocations),
                    "trajectory_sha256": trajectory, "pso_seconds_with_observer": seconds,
                    "history": result.history, "trace": trace,
                    "mb_upper": cap["mb_upper"], "search_s_interval": configs[variant]["bounds"]["s"]}
                paired[variant] = row
                rows.append(row)
            if paired["base"]["initial_normalized_swarm_sha256"] != paired["rf_limited"]["initial_normalized_swarm_sha256"]:
                raise ArithmeticError("Paired initial normalized swarms differ")
            if configs["base"]["bounds"] == configs["rf_limited"]["bounds"]:
                if paired["base"]["trajectory_sha256"] != paired["rf_limited"]["trajectory_sha256"]:
                    raise ArithmeticError("Nonbinding RF control changed the PSO trajectory")
    value = {"manifest_sha256": manifest_sha, "search_entropy": entropy, "rf_state": state,
             "rf_interval": interval, "bob_cap": cap, "geometry": geometry, "rows": rows}
    pilot.commit(helper, path, value)
    del bank
    gc.collect()
    return value, False


def audit_group(pilot, helper, dev, archive, plan, modules, spec, job, search, output, manifest_sha, anchor_sha, stream):
    pilot.verify_freeze(output, anchor_sha)
    path = output / "audit" / (job["id"] + ".json")
    saved = pilot.committed(helper, path)
    if saved is not None:
        if saved["manifest_sha256"] != manifest_sha or saved["allocations_sha256"] != anchor_sha:
            raise ValueError("Audit cache does not match the frozen proposal family")
        return saved, True
    root = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    entropy = [root, spec["layout_id"], spec["n_public"], stream]
    c, layout, bank, _ = pilot.generate_bank(dev, archive, modules, job, 100000, entropy)
    radio = dict(c, total_dbm=spec["power_dbm"])
    state = rf_state(radio, layout, modules["metrics"])
    if state != search["rf_state"]:
        raise ArithmeticError("Search and audit use different deterministic RF budgets")
    x, y = np.abs(bank.h_tilde[:, -1]) ** 2, np.abs(bank.g_scalar_tilde[:, -1]) ** 2
    ddof = c.get("moment_ddof", 1)
    moments = (x.mean(), y.mean(), x.var(ddof=ddof), y.var(ddof=ddof), float(np.cov(x, y, ddof=ddof)[0, 1]))
    memo, rows = {}, []
    for row in search["rows"]:
        key = tuple(row["allocation"])
        if key not in memo:
            # Dung bounds goc de danh gia phan bo vat ly, khong decode lai/clip nghiem.
            raw = modules["stable"].raw_assessment(radio, layout, bank, np.asarray(row["order"], int),
                  row["allocation"], archive["certificate_pool_size"], archive["certificate_alpha_per_group"])
            old, full = pilot.gamma_pair(modules, radio, layout, moments, row["allocation"])
            if abs(old - raw["dep_gamma"]) > 5e-10:
                raise ArithmeticError("Gamma audit disagrees with the authenticated evaluator")
            powers, flags = rf_checks(state, row["allocation"][-1], plan["profile"])
            memo[key] = {**raw, "dep_gamma_baseline": old, "dep_gamma_with_covariance": full,
                         **powers, "rf_checks": flags}
        raw = memo[key]
        non_dep = all(raw["point_checks_without_dep"].values()) and all(raw["bound_checks_without_dep"].values())
        communication = bool(non_dep and raw["dep_lower"] >= row["xi"] and raw["dep_gamma_with_covariance"] >= row["xi"])
        rf_ok = bool(all(raw["rf_checks"].values()))
        passed = communication and rf_ok
        # Ca hai variant cung mot bo cham moi; khong doi dinh nghia pass giua hai dong.
        rows.append({**{k: v for k, v in row.items() if k not in ("history", "trace")}, **raw,
                     "passed_communication": communication, "passed_rf": rf_ok, "passed": passed,
                     "gated_bob_rate": raw["bob_rate"] if passed else 0.})
    value = {"manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha, "fresh_audit_entropy": entropy,
             "fresh_audit_samples": 100000, "unique_allocations_assessed": len(memo), "rows": rows}
    pilot.commit(helper, path, value)
    del bank, x, y
    gc.collect()
    return value, False


def table(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, rr in sorted(groups.items()):
        accepted = [r for r in rr if r["passed"]]
        result.append({**dict(zip(keys, key)), "runs": len(rr), "passed": len(accepted),
            "pass_rate": len(accepted) / len(rr), "communication_passed": sum(r["passed_communication"] for r in rr),
            "rf_passed": sum(r["passed_rf"] for r in rr),
            "communication_passed_but_rf_failed": sum(r["passed_communication"] and not r["passed_rf"] for r in rr),
            "mean_gated_bob_rate": float(np.mean([r["gated_bob_rate"] for r in rr])),
            "mean_rate_passed": float(np.mean([r["bob_rate"] for r in accepted])) if accepted else None,
            "mean_rate_all_proposals": float(np.mean([r["bob_rate"] for r in rr])),
            "mean_s": float(np.mean([r["allocation"][-1] for r in rr])),
            "min_s": min(r["allocation"][-1] for r in rr), "max_s": max(r["allocation"][-1] for r in rr),
            "max_alice_mean_rf_w": max(r["alice_mean_rf_w"] for r in rr),
            "max_ris_mean_rf_w": max(r["ris_mean_rf_w"] for r in rr), "max_rho2": max(r["rho2"] for r in rr),
            "mean_pso_seconds_with_observer": float(np.mean([r["pso_seconds_with_observer"] for r in rr]))})
    return result


def aggregate(helper, output, searches, audits, info, plan, manifest_sha, anchor_sha, unchanged, executed, seconds):
    rows = [r for a in audits for r in a["rows"]]
    paired = defaultdict(dict)
    for r in rows:
        paired[(r["job_id"], r["pso_seed"], r["budget"])][r["variant"]] = r
    differences = []
    for key, pair in sorted(paired.items()):
        a, b = pair["base"], pair["rf_limited"]
        differences.append({"job_id": key[0], "layout_id": a["layout_id"], "n_public": a["n_public"],
            "pso_seed": key[1], "budget": key[2], "base_passed": a["passed"], "rf_limited_passed": b["passed"],
            "pass_change": int(b["passed"]) - int(a["passed"]),
            "gated_rate_change": b["gated_bob_rate"] - a["gated_bob_rate"], "bob_rate_change": b["bob_rate"] - a["bob_rate"],
            "normalized_initial_swarm_identical": a["initial_normalized_swarm_sha256"] == b["initial_normalized_swarm_sha256"],
            "physical_initial_swarm_identical": a["initial_physical_swarm_sha256"] == b["initial_physical_swarm_sha256"]})
    domains = [{**{k: r[k] for k in ("job_id", "layout_id", "n_public", "power_dbm", "xi")},
                **s["rf_state"], **s["rf_interval"], "mb_upper": s["bob_cap"]["mb_upper"]}
               for s in searches for r in s["rows"][:1]]
    sensitivity = []
    for s in searches:
        spec = s["rows"][0]
        for cr in plan["sensitivity"]["ris_caps_w"]:
            for db in plan["sensitivity"]["gain_caps_db"]:
                pr = {**plan["profile"], "ris_mean_rf_max_w": cr, "element_power_gain_max": 10. ** (db / 10)}
                sensitivity.append({"job_id": spec["job_id"], "n_public": spec["n_public"], "ris_cap_w": cr,
                                    "gain_cap_db": db, **rf_interval(s["rf_state"], [.05, .95], pr)})
    # Bootstrap theo layout: giu K va cac seed cung layout trong mot cum.
    bootstrap = []
    for budget in sorted({r["budget"] for r in rows}):
        for regime in ("all_k", "k2_to_5", "k6"):
            selected = [r for r in differences if r["budget"] == budget and
                        (regime == "all_k" or (r["n_public"] == 6) == (regime == "k6"))]
            layouts = sorted({r["layout_id"] for r in selected})
            values = np.asarray([np.mean([r["gated_rate_change"] for r in selected if r["layout_id"] == lid]) for lid in layouts])
            rng = np.random.default_rng(plan["bootstrap_seed"] + budget + (0 if regime == "all_k" else 1 if regime == "k2_to_5" else 2))
            samples = values[rng.integers(0, len(values), size=(plan["bootstrap_resamples"], len(values)))].mean(axis=1)
            bootstrap.append({"budget": budget, "regime": regime, "layout_clusters": len(values),
                "mean_paired_gated_rate_change": float(values.mean()), "percentile_95_lower": float(np.quantile(samples, .025)),
                "percentile_95_upper": float(np.quantile(samples, .975)), "scope": "Exploratory paired layout bootstrap; input-extrema pilot"})
    groups = table(rows, ("variant", "budget"))
    by_k = table(rows, ("n_public", "variant", "budget"))
    helper.write_csv(output / "by_variant_budget.csv", groups)
    helper.write_csv(output / "by_k.csv", by_k)
    helper.write_csv(output / "paired_changes.csv", differences)
    helper.write_csv(output / "domains.csv", domains)
    helper.write_csv(output / "domain_sensitivity.csv", sensitivity)
    helper.write_csv(output / "cluster_bootstrap.csv", bootstrap)
    flat = [{**{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
             "allocation": json.dumps(r["allocation"]), "rf_checks": json.dumps(r["rf_checks"])} for r in rows]
    helper.write_csv(output / "physics_rows.csv", flat)
    summary = {"schema": SCHEMA, "completed": True, "mode": info["mode"], "preflight": info,
        "new_pso_runs": len(rows), "new_training_runs": 0, "objective_evaluations": sum(r["objective_evaluations"] for r in rows),
        "pso_runs_executed_this_invocation": executed, "pso_runs_reused_from_cache": len(rows) - executed,
        "paired_comparisons": len(differences), "same_initial_normalized_swarm_all_pairs": all(r["normalized_initial_swarm_identical"] for r in differences),
        "same_initial_physical_swarm_pairs": sum(r["physical_initial_swarm_identical"] for r in differences),
        "physical_pass_changed_pairs": sum(r["pass_change"] != 0 for r in differences),
        "passes_gained": sum(r["pass_change"] > 0 for r in differences), "passes_lost": sum(r["pass_change"] < 0 for r in differences),
        "rf_limited_rf_failures": sum(r["variant"] == "rf_limited" and not r["passed_rf"] for r in rows),
        "rf_limited_rf_violating_search_evaluations": sum(r["rf_violating_evaluations"] for r in rows if r["variant"] == "rf_limited"),
        "by_variant_budget": groups, "by_k": by_k, "cluster_bootstrap": bootstrap,
        "s_interval_lower_min": min(d["s_lower"] for d in domains), "s_interval_upper_min": min(d["s_upper"] for d in domains),
        "s_interval_upper_max": max(d["s_upper"] for d in domains),
        "original_files_verified_unchanged": unchanged, "manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha,
        "seconds": seconds, "final_test_used": False, "rf_interval_rule": "Exact mean RF, monotonicity certified on inherited s interval",
        "audit_rule": "Same full-covariance Gamma + empirical DEP/DKW + inherited QoS/outage point/confidence checks + exact mean RF/gain caps for both variants",
        "scope": "Development PSO pilot only. No global optimum, deployment, device certification or generalization claim.",
        "timing_scope": "PSO plus passive observer; excludes channel generation and audit; not deployment latency"}
    helper.write_json(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("by_k", "cluster_bootstrap")}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--plan", type=Path, default=HERE / "rf_plan.json")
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
    dev, runtime, archive, plan, modules, specs, seeds, budgets, info = preflight(bounds, pilot, helper, args.development, args.plan, selected)
    if args.check:
        jobs = jobs_for(plan)
        intervals = []
        # Tai tao hinh hoc, khong sinh bank fading hay chay PSO trong --check.
        for spec in specs:
            c, layout, _ = modules["continuous"].geometry_from(read(dev / "inputs/stage_plan.json")["geometry_spec"],
                read(dev / "inputs/physics.json"), read(dev / "inputs/dataset.json"), jobs[spec["job_id"]], 10000)
            c["total_dbm"] = spec["power_dbm"]
            interval = rf_interval(rf_state(c, layout, modules["metrics"]), c["bounds"]["s"], plan["profile"])
            intervals.append({"job_id": spec["job_id"], **interval})
        print(json.dumps({"ready": all(x["pso_usable"] for x in intervals), **info, "new_pso_runs": 0, "intervals": intervals}, indent=2))
        if not all(x["pso_usable"] for x in intervals):
            raise ValueError("A declared RF domain is empty or a singleton; no silent cap relaxation")
        return
    output = (args.output or Path("results/rf_limits" + ("_quick" if args.quick else ""))).resolve()
    protected = (dev, runtime, HERE, Path(bounds.__file__).parent, Path(pilot.__file__).parent)
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
        raise ValueError("Use an output separate from saved experiments and tool folders")
    if output.is_dir() and any(output.iterdir()) and not (output / "manifest.json").exists():
        raise ValueError("Output is an unrelated nonempty folder")
    before = helper.inventory(dev)
    identity = {"script_text_sha256": text_digest(__file__), "plan_sha256": digest(args.plan),
                "source_signature": info["code_and_input_signature"], "dependencies": plan["dependency_text_sha256"],
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    manifest = {"schema": SCHEMA, "mode": selected, "identity": identity, "cases": specs, "seeds": seeds,
                "budgets": budgets, "streams": plan["streams"], "rf_profile": plan["profile"],
                "preflight": {k: v for k, v in info.items() if k != "runtime_path"},
                "both_variants_full_covariance": True, "both_variants_bob_qos_cap": True,
                "same_joint_audit_for_both": True, "all_searches_frozen_before_audit": True,
                "covariance_evaluator_source": modules["cov_source"], "new_training_runs": 0}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError("Output belongs to another code/plan/environment. Choose a new output folder")
    else:
        helper.write_json(path, manifest)
    manifest_sha, started = digest(path), time.perf_counter()
    searches, executed, jobs = [], 0, jobs_for(plan)
    for i, spec in enumerate(specs, 1):
        result, cached = search_group(bounds, pilot, helper, dev, archive, plan, modules, spec, jobs[spec["job_id"]], seeds, budgets, output, manifest_sha)
        searches.append(result)
        executed += 0 if cached else len(result["rows"])
        print(f"RF search group {i}/{len(specs)} cached={cached}", flush=True)
    anchor_sha = pilot.freeze_search(helper, output, specs, manifest_sha)
    print("All paired PSO proposals frozen. Opening independent development audit banks.", flush=True)
    audits = []
    for i, spec in enumerate(specs, 1):
        result, cached = audit_group(pilot, helper, dev, archive, plan, modules, spec, jobs[spec["job_id"]], searches[i-1],
            output, manifest_sha, anchor_sha, info["fresh_audit_stream"])
        audits.append(result)
        print(f"RF audit group {i}/{len(specs)} cached={cached}", flush=True)
    pilot.verify_freeze(output, anchor_sha)
    if before != helper.inventory(dev):
        raise RuntimeError("An original development file changed; do not accept this run")
    aggregate(helper, output, searches, audits, info, plan, manifest_sha, anchor_sha, len(before), executed, time.perf_counter() - started)


if __name__ == "__main__":
    main()
