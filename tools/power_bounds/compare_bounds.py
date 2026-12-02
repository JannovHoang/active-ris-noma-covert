"""Compare PSO domains with analytical Bob-power caps on fresh development cases.

All three domains use the same full-covariance Gamma evaluator. The original
7h snapshot is read-only. No new training, hardware caps or final-test access.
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

# Ngan Python ghi cache vao source_snapshot va cac bo cong cu da co.
sys.dont_write_bytecode = True
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
SCHEMA = "bob_power_bounds_pilot_v1"
DOMAINS = ("legacy", "qos_bound", "search_bound")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_pilot(path=None):
    # Trong du an, power_bounds va covariance_audit la hai folder cung cap.
    path = Path(path).resolve() if path else HERE.parent / "covariance_audit"
    for name in ("compare_pso.py", "audit_covariance.py"):
        if not (path / name).is_file():
            raise ValueError(f"Missing {path / name}; keep the earlier covariance tools beside power_bounds")
    sys.path.insert(0, str(path))
    pilot = importlib.import_module("compare_pso")
    if Path(pilot.__file__).resolve().parent != path:
        raise ValueError("Imported compare_pso.py from the wrong folder")
    return pilot, pilot.load_helper()


def bob_cap(c, margin=0.0):
    qos = np.asarray(c["requirements"]["qos_public"], float) + margin
    if qos.shape != (c["n_public"],) or not np.all(np.isfinite(qos)) or np.any(qos <= 0):
        raise ValueError("The Bob-power bound requires positive finite per-public QoS")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("QoS margin must be finite and nonnegative")
    k2 = c["kappa"] ** 2
    # Tong tran rate telescope: sum R_j <= log2((1+kappa^2)/(mb+kappa^2)).
    # Dung QoS trung binh, khong dung target SIC 0.10 de tinh can nay.
    theoretical = float((1 + k2) * np.exp2(-float(qos.sum())) - k2)
    lo, old_hi = c["bounds"]["mb"]
    upper = min(float(old_hi), theoretical)
    if upper <= lo:
        raise ValueError("The necessary Bob-power cap leaves no positive-width PSO interval")
    return {"theoretical_upper": theoretical, "upper": upper, "lower": float(lo),
            "qos_per_public": qos.tolist(), "qos_sum": float(qos.sum()), "qos_margin": float(margin)}


def domain_config(c, domain, search_margin):
    if domain not in DOMAINS:
        raise ValueError("Unknown PSO domain")
    qos = bob_cap(c)
    search = bob_cap(c, search_margin)
    # Chi sua ban sao bounds; mo hinh vat ly va yeu cau goc duoc giu nguyen.
    cfg = deepcopy(c)
    upper = float(c["bounds"]["mb"][1]) if domain == "legacy" else (qos if domain == "qos_bound" else search)["upper"]
    cfg["bounds"]["mb"] = [float(c["bounds"]["mb"][0]), upper]
    return cfg, {"mb_lower": cfg["bounds"]["mb"][0], "mb_upper": upper,
                 "qos_cap": qos["upper"], "search_cap": search["upper"],
                 "qos_theoretical_cap": qos["theoretical_upper"], "search_theoretical_cap": search["theoretical_upper"]}


def declared_jobs(config):
    return {s["job_id"]: {"id": s["job_id"], "layout_id": s["layout_id"],
            "n_public": s["n_public"], "split": "validation", "regime": "fresh_development"}
            for s in config["cases"]}


def preflight(pilot, helper, development, config_path, mode):
    dev, runtime, _, original = helper.preflight(development)
    archive = read(dev / "plan.json")
    pilot.validate_archive(dev, archive)
    config = read(config_path)
    if config.get("schema") != SCHEMA or config["development_plan_sha256"] != digest(dev / "plan.json"):
        raise ValueError("The bounds plan does not match the saved development experiment")
    if config["domains"] != list(DOMAINS) or config["seeds"] != [101, 202, 303] or config["budgets"] != [150, 1800]:
        raise ValueError("The declared domain/seed/budget comparison changed")
    if len(config["cases"]) != 20 or config["public_counts"] != [2, 3, 4, 5, 6]:
        raise ValueError("Use the declared twenty development cases with K=2..6")
    old_ids = {j["layout_id"] for j in archive["jobs"]} | set(archive.get("test_layout_ids", []))
    geometry = read(dev / "inputs/stage_plan.json")["geometry_spec"]
    dataset = read(dev / "inputs/dataset.json")
    for ids in dataset.get("config", {}).get("splits", {}).values():
        old_ids.update(ids)
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    modules = pilot.load_modules(helper, runtime)
    by_layout = defaultdict(list)
    for spec in config["cases"]:
        if spec["layout_id"] in old_ids or spec["n_public"] not in config["public_counts"]:
            raise ValueError("Fresh pilot geometry overlaps the old train/development/test layout IDs")
        by_layout[spec["layout_id"]].append(spec)
    if sorted(by_layout) != config["layout_ids"] or len(by_layout) != 4:
        raise ValueError("Unexpected fresh development layouts")
    # Case duoc chon tu schedule input LHS truoc khi xem ket qua tim kiem/audit.
    for layout_id, specs in by_layout.items():
        schedule = modules["continuous"].parameter_cases(geometry["config"], root_seed, layout_id)
        rule = config["selection_rules"][str(layout_id)]
        field = "xi" if "xi" in rule else "power_dbm"
        selected = sorted(schedule, key=lambda x: (x[field], x["case_index"]), reverse=rule.startswith("max"))[0]
        if sorted(s["n_public"] for s in specs) != config["public_counts"]:
            raise ValueError("Each fresh layout must contain exactly K=2..6")
        for spec in specs:
            if any(spec[k] != selected[k] for k in ("case_index", "power_dbm", "xi")):
                raise ValueError("Declared case differs from the input-only selection rule")
    streams = config["streams"]
    if len(set(streams.values())) != len(streams) or any(v in range(10701, 10763) for v in streams.values()):
        raise ValueError("Use fresh, distinct search/PSO/audit streams")
    specs = config["cases"] if mode == "full" else config["cases"][:5]
    seeds = config["seeds"] if mode == "full" else config["seeds"][:1]
    budgets = config["budgets"] if mode == "full" else config["budgets"][:1]
    if len({s["job_id"] for s in specs}) != len(specs):
        raise ValueError("Each pilot bank must have exactly one declared operating case")
    if len(seeds) * len(budgets) * len(DOMAINS) > archive["certificate_pool_size"]:
        raise ValueError("Proposal family exceeds the inherited statistical pool")
    if len(specs) > archive["certificate_groups_upper_bound"]:
        raise ValueError("Pilot banks exceed the inherited statistical group allocation")
    info = {**original, "mode": mode, "cases": len(specs), "layouts": len({s["layout_id"] for s in specs}),
            "public_counts": sorted({s["n_public"] for s in specs}),
            "planned_pso_runs": len(specs) * len(seeds) * len(budgets) * len(DOMAINS),
            "planned_objective_evaluations": len(specs) * len(seeds) * len(DOMAINS) * sum(budgets),
            "paired_comparisons_vs_legacy": len(specs) * len(seeds) * len(budgets) * 2,
            "search_samples": archive["settings"]["search_samples"], "audit_samples": archive["settings"]["audit_samples"],
            "fresh_audit_stream": streams["audit_" + mode], "final_test_used": False, "new_training_runs": 0}
    return dev, runtime, archive, config, modules, specs, seeds, budgets, info


class LoggedObjective:
    def __init__(self, base, caps, swarm_size):
        self.base, self.k = base, base.k
        self.caps, self.swarm_size = caps, swarm_size
        self.calls, self.first_feasible = 0, None
        self.above_qos_cap, self.above_search_cap = 0, 0
        self.initial_allocations = []

    def evaluate(self, z, xi):
        outcome = self.base.evaluate(z, xi)
        self.calls += 1
        a = outcome.metrics["allocation_sic_order"]
        mb = a["mb"]
        if self.calls <= self.swarm_size:
            self.initial_allocations.append([mb, *a["public"], a["s"]])
        if outcome.feasible and self.first_feasible is None:
            self.first_feasible = self.calls
        # Dung sai duoi day chi de dem diagnostic, khong doi dieu kien cham.
        self.above_qos_cap += int(mb > self.caps["qos_cap"] + 1e-12)
        self.above_search_cap += int(mb > self.caps["search_cap"] + 1e-12)
        if mb > self.caps["search_cap"] + 1e-10 and np.all(np.asarray(outcome.metrics["public_mean_rate_bit_s_hz"]) >= self.base.qos):
            raise ArithmeticError("A candidate violates the necessary total-public-rate ceiling")
        return outcome


def search_group(pilot, helper, dev, archive, config, modules, spec, job, seeds, budgets, output, manifest_sha):
    path = output / "search" / (job["id"] + ".json")
    cached = pilot.committed(helper, path)
    if cached is not None:
        if cached["manifest_sha256"] != manifest_sha:
            raise ValueError("Search cache has a different manifest")
        return cached, True
    if (output / "allocations_frozen.json").exists():
        raise ValueError("Cannot rerun search after audit authorization")
    root_seed = read(dev / "inputs/physics.json")["base_config"]["root_seed"]
    entropy = [root_seed, spec["layout_id"], spec["n_public"], config["streams"]["search"]]
    c, layout, bank, geometry = pilot.generate_bank(dev, archive, modules, job, archive["settings"]["search_samples"], entropy)
    order = modules["channels"].public_order(bank)
    radio = dict(c, total_dbm=spec["power_dbm"])
    rows, configs, caps = [], {}, {}
    for domain in DOMAINS:
        configs[domain], caps[domain] = domain_config(radio, domain, archive["settings"]["search_qos_margin"])
    for seed in seeds:
        for budget in budgets:
            settings = pilot.settings_for(archive, budget, modules["pso"])
            pso_entropy = [root_seed, spec["layout_id"], spec["n_public"], config["streams"]["pso"], seed, spec["case_index"]]
            rotation = (seed + budget + spec["layout_id"]) % len(DOMAINS)
            choices = DOMAINS[rotation:] + DOMAINS[:rotation]
            matched = {}
            for domain in choices:
                # Ca ba mien deu dung Gamma co covariance, cung SINR/QoS/outage.
                base = pilot.make_objective(modules, configs[domain], layout, bank, order,
                    archive["settings"]["search_qos_margin"], "with_covariance")
                observed = LoggedObjective(base, caps[domain], settings.swarm_size)
                result, trace, trajectory, elapsed = pilot.run_one(modules, observed,
                    spec["xi"] + archive["settings"]["search_dep_margin"], settings, pso_entropy)
                if observed.calls != budget:
                    raise ArithmeticError("Actual objective-call budget differs from plan")
                mb, public, split = modules["core"].decode_allocation(result.position, spec["n_public"], configs[domain]["bounds"])
                allocation, _ = modules["core"].original_allocation(mb, public, split, order, configs[domain]["bounds"])
                row = {**spec, **caps[domain], "variant": domain, "pso_seed": seed, "budget": budget,
                    "id": f"{job['id']}_c{spec['case_index']:03d}_s{seed}_b{budget}_{domain}",
                    "pso_entropy": pso_entropy, "order": order.tolist(), "allocation": allocation.tolist(),
                    "position": result.position.tolist(), "objective_evaluations": result.evaluations,
                    "feasible_evaluations": result.feasible_evaluations,
                    "feasible_evaluation_fraction": result.feasible_evaluations / result.evaluations,
                    "evaluations_until_first_feasible": observed.first_feasible,
                    "evaluations_above_qos_cap": observed.above_qos_cap,
                    "evaluations_above_search_cap": observed.above_search_cap,
                    "search_feasible": result.outcome.feasible, "search_rate": result.outcome.score,
                    "search_dep_gamma": result.outcome.metrics["dep_min"], "search_violation": result.outcome.violation,
                    "search_layout_eligible": base.layout_eligible,
                    "initial_normalized_swarm_sha256": trace[0]["positions_sha256"],
                    "initial_physical_swarm_sha256": pilot.array_digest(observed.initial_allocations),
                    "trajectory_sha256": trajectory, "trace": trace, "history": result.history,
                    "pso_seconds_with_observer": elapsed}
                matched[domain] = row
                rows.append(row)
                print(f"Bounds PSO: {row['id']} evaluations={budget}", flush=True)
            baseline = matched["legacy"]
            for domain in DOMAINS[1:]:
                candidate = matched[domain]
                if candidate["initial_normalized_swarm_sha256"] != baseline["initial_normalized_swarm_sha256"]:
                    raise ArithmeticError("Normalized initial swarm must match across all domains")
                if candidate["mb_upper"] == baseline["mb_upper"]:
                    # Doi chung: can khong chat hon thi anh xa va PSO phai giu nguyen.
                    if candidate["trajectory_sha256"] != baseline["trajectory_sha256"] or candidate["allocation"] != baseline["allocation"]:
                        raise ArithmeticError("A nonbinding cap changed the original PSO trajectory")
    value = {"manifest_sha256": manifest_sha, "search_entropy": entropy,
             "receiver_xy": layout.receiver_xy.tolist(), "los_sha256": geometry.get("los_sha256"), "rows": rows}
    pilot.commit(helper, path, value)
    del bank, base
    gc.collect()
    return value, False


def summary_table(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    table = []
    for values, rr in sorted(groups.items()):
        passing = [r["bob_rate"] for r in rr if r["passed"]]
        first = [r["evaluations_until_first_feasible"] for r in rr if r["evaluations_until_first_feasible"] is not None]
        table.append({**dict(zip(keys, values)), "runs": len(rr), "passed": sum(r["passed"] for r in rr),
            "pass_rate": float(np.mean([r["passed"] for r in rr])),
            "mean_gated_bob_rate": float(np.mean([r["gated_bob_rate"] for r in rr])),
            "mean_rate_passed": float(np.mean(passing)) if passing else None,
            "mean_feasible_evaluation_fraction": float(np.mean([r["feasible_evaluation_fraction"] for r in rr])),
            "runs_with_search_feasible_candidate": sum(r["evaluations_until_first_feasible"] is not None for r in rr),
            "mean_first_feasible_eval_conditional": float(np.mean(first)) if first else None,
            "evaluations_above_qos_cap": sum(r["evaluations_above_qos_cap"] for r in rr),
            "evaluations_above_search_cap": sum(r["evaluations_above_search_cap"] for r in rr),
            "mean_pso_seconds_with_observer": float(np.mean([r["pso_seconds_with_observer"] for r in rr]))})
    return table


def aggregate(pilot, helper, output, searches, audits, info, manifest_sha, anchor_sha, unchanged, executed, seconds):
    rows = [r for item in audits for r in item["rows"]]
    by_domain = summary_table(rows, ("variant", "budget"))
    by_k = summary_table(rows, ("n_public", "variant", "budget"))
    grouped = defaultdict(dict)
    for row in rows:
        grouped[(row["job_id"], row["pso_seed"], row["budget"])][row["variant"]] = row
    pairs = []
    for _, group in sorted(grouped.items()):
        a = group["legacy"]
        for domain in DOMAINS[1:]:
            b = group[domain]
            pairs.append({"case_id": f"{a['job_id']}_c{a['case_index']:03d}", "layout_id": a["layout_id"],
                "n_public": a["n_public"], "pso_seed": a["pso_seed"], "budget": a["budget"], "variant": domain,
                "mb_upper_legacy": a["mb_upper"], "mb_upper_new": b["mb_upper"],
                "cap_binding": b["mb_upper"] < a["mb_upper"],
                "same_normalized_initial_swarm": a["initial_normalized_swarm_sha256"] == b["initial_normalized_swarm_sha256"],
                "same_physical_initial_swarm": a["initial_physical_swarm_sha256"] == b["initial_physical_swarm_sha256"],
                "trajectory_changed": a["trajectory_sha256"] != b["trajectory_sha256"],
                "allocation_max_abs_change": float(np.max(np.abs(np.asarray(a["allocation"]) - b["allocation"]))),
                "legacy_passed": a["passed"], "new_passed": b["passed"], "pass_changed": a["passed"] != b["passed"],
                "legacy_bob_rate": a["bob_rate"], "new_bob_rate": b["bob_rate"],
                "bob_rate_change": b["bob_rate"] - a["bob_rate"], "gated_bob_rate_change": b["gated_bob_rate"] - a["gated_bob_rate"],
                "feasible_fraction_change": b["feasible_evaluation_fraction"] - a["feasible_evaluation_fraction"]})
    if not all(p["same_normalized_initial_swarm"] for p in pairs):
        raise ArithmeticError("The paired normalized random streams differ")
    for row in rows:
        if row["allocation"][0] > row["qos_cap"] + 1e-10 and row["point_checks_without_dep"]["public_average_qos"]:
            raise ArithmeticError("A physical assessment contradicts the necessary public-QoS cap")
    helper.write_csv(output / "by_domain_budget.csv", by_domain)
    helper.write_csv(output / "by_k_domain.csv", by_k)
    helper.write_csv(output / "paired_results.csv", pairs)
    helper.write_csv(output / "run_results.csv", [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    nonbinding = [p for p in pairs if not p["cap_binding"]]
    summary = {"schema": SCHEMA, "completed": True, "mode": info["mode"], "preflight": info,
        "new_pso_runs": len(rows), "objective_evaluations": sum(r["objective_evaluations"] for r in rows),
        "pso_runs_executed_this_invocation": executed, "pso_runs_reused_from_cache": len(rows) - executed,
        "new_training_runs": 0, "paired_comparisons_vs_legacy": len(pairs),
        "same_normalized_initial_swarm_all_pairs": True,
        "nonbinding_control_pairs": len(nonbinding),
        "nonbinding_controls_identical": all(not p["trajectory_changed"] and p["allocation_max_abs_change"] == 0 for p in nonbinding),
        "binding_pairs": sum(p["cap_binding"] for p in pairs),
        "physical_pass_changed_pairs": sum(p["pass_changed"] for p in pairs),
        "passes_gained": sum(not p["legacy_passed"] and p["new_passed"] for p in pairs),
        "passes_lost": sum(p["legacy_passed"] and not p["new_passed"] for p in pairs),
        "by_domain_budget": by_domain, "by_k_domain": by_k,
        "manifest_sha256": manifest_sha, "allocations_sha256": anchor_sha,
        "original_files_verified_unchanged": unchanged, "fresh_layout_ids": sorted({r["layout_id"] for r in rows}),
        "fresh_pilot_audit": True, "final_test_used": False, "hardware_caps_added": False,
        "neural_heads_changed": False, "seconds": seconds,
        "audit_rule": "Common full-covariance Gamma, empirical DEP/DKW, original QoS 0.20 and all original QoS/outage confidence checks",
        "scope": f"{info['layouts']} fresh development layouts, K=2..6; not the final benchmark or a proof of faster convergence/generalization.",
        "timing_scope": "Fixed evaluation budgets, passive observers included; excludes bank generation and audit. Domain tightening changes the physical initialization mapping."}
    helper.write_json(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("preflight", "by_domain_budget", "by_k_domain")}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    parser.add_argument("--plan", type=Path, default=HERE / "bounds_plan.json")
    parser.add_argument("--covariance-tools", type=Path)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    pilot, helper = load_pilot(args.covariance_tools)
    selected_mode = "quick" if args.quick else "full"
    dev, runtime, archive, config, modules, specs, seeds, budgets, info = preflight(pilot, helper, args.development, args.plan, selected_mode)
    if args.check:
        print(json.dumps({"ready": True, **info, "new_pso_runs": 0, "selected_cases": specs}, indent=2))
        return
    output = (args.output or Path("results/power_bounds" + ("_quick" if args.quick else ""))).resolve()
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (dev, runtime)):
        raise ValueError("Output must be separate from original results and frozen runtime")
    before = helper.inventory(dev)
    # Khoa cache theo code, dependency, inputs va phien ban moi truong so hoc.
    identity = {"schema": SCHEMA, "mode": selected_mode, "script_sha256": digest(__file__),
                "plan_sha256": digest(args.plan), "source_signature": info["code_and_input_signature"],
                "pilot_text_sha256": hashlib.sha256(Path(pilot.__file__).read_text(encoding="utf-8-sig").encode()).hexdigest(),
                "helper_text_sha256": hashlib.sha256(Path(helper.__file__).read_text(encoding="utf-8-sig").encode()).hexdigest(),
                "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    manifest = {"identity": identity, "preflight": {k: v for k, v in info.items() if k != "runtime_path"},
                "selected_cases": specs, "seeds": seeds, "budgets": budgets, "domains": list(DOMAINS),
                "streams": config["streams"], "all_searches_frozen_before_audit": True,
                "physical_qos_changed": False, "new_hardware_caps": False,
                "common_gamma": "full_covariance", "pso_settings": archive["pso_settings"],
                "physical_initialization_same_only_for_nonbinding_caps": True}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError("Output belongs to different code/plan/environment; choose a new output folder")
    else:
        helper.write_json(manifest_path, manifest)
    manifest_sha = digest(manifest_path)
    jobs = declared_jobs(config)
    searches, executed = [], 0
    started = time.perf_counter()
    for i, spec in enumerate(specs, 1):
        result, cached = search_group(pilot, helper, dev, archive, config, modules, spec, jobs[spec["job_id"]], seeds, budgets, output, manifest_sha)
        searches.append(result)
        executed += 0 if cached else len(result["rows"])
        print(f"Search group {i}/{len(specs)} cached={cached}", flush=True)
    anchor_sha = pilot.freeze_search(helper, output, specs, manifest_sha)
    print("All domain-comparison searches frozen. Opening fresh audit banks.", flush=True)
    audits = []
    for i, spec in enumerate(specs, 1):
        result, cached = pilot.audit_group(helper, dev, archive, modules, spec, jobs[spec["job_id"]], searches[i-1],
            output, manifest_sha, anchor_sha, info["fresh_audit_stream"])
        audits.append(result)
        print(f"Audit group {i}/{len(specs)} cached={cached}", flush=True)
    pilot.verify_freeze(output, anchor_sha)
    if before != helper.inventory(dev):
        raise RuntimeError("Original development data changed during this pilot")
    aggregate(pilot, helper, output, searches, audits, info, manifest_sha, anchor_sha, len(before), executed, time.perf_counter()-started)


if __name__ == "__main__":
    main()
