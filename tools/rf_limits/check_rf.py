"""Numerical RF-domain tests and independent checks of a completed pilot."""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import compare_rf as rf


def numerical_checks():
    rng = np.random.default_rng(11071)
    profile = rf.read(rf.HERE / "rf_plan.json")["profile"]
    classifications = identities = 0
    for _ in range(200):
        # Bao phu ca noise-limited va signal-limited de tranh chi test mien sat tran.
        v = {"p0_w": float(10. ** rng.uniform(-1, 1.5)), "kappa2": .01, "n": int(rng.integers(1, 129)),
             "loss_ar": float(10. ** rng.uniform(0, 6)), "noise_r_w": float(10. ** rng.uniform(-13, 0))}
        p = {**profile, "alice_mean_rf_max_w": float(10. ** rng.uniform(-1, 2)),
             "ris_mean_rf_max_w": float(10. ** rng.uniform(-2, 2)),
             "element_power_gain_max": float(10. ** rng.uniform(-1, 4))}
        interval = rf.rf_interval(v, [.05, .95], p)
        for s in np.linspace(.05, .95, 201):
            vals, flags = rf.rf_checks(v, s, p)
            inside = interval["s_lower"] - 1e-13 <= s <= interval["s_upper"] + 1e-13
            if inside != all(flags.values()):
                raise AssertionError("The RF interval differs from direct exact cap checks")
            pa = (1 - s) * v["p0_w"]
            # Oracle doc lap: tinh truc tiep nang luong tren tung phan tu RIS.
            expected = vals["rho2"] * sum((1 + v["kappa2"]) * pa / v["loss_ar"] + v["noise_r_w"] for _ in range(v["n"]))
            if not np.isclose(expected, vals["ris_mean_rf_w"], rtol=3e-14, atol=0):
                raise AssertionError("Mean RF energy does not match the per-element sum")
            classifications += 1
        if interval["pso_usable"]:
            for s in (interval["s_lower"], interval["s_upper"]):
                if not all(rf.rf_checks(v, s, p)[1].values()):
                    raise AssertionError("An RF boundary violates a cap")
                identities += 1
    v = {"p0_w": 10., "kappa2": .01, "n": 32, "loss_ar": 20000., "noise_r_w": 1e-13}
    if rf.rf_interval(v, [.05, .95], {**profile, "ris_mean_rf_max_w": .1})["nonempty"]:
        raise AssertionError("An incompatible RF cap did not produce an empty domain")
    loose = {**profile, "alice_mean_rf_max_w": 1e6, "ris_mean_rf_max_w": 1e6, "element_power_gain_max": 1e12}
    if (rf.rf_interval(v, [.05, .95], loose)["s_lower"], rf.rf_interval(v, [.05, .95], loose)["s_upper"]) != (.05, .95):
        raise AssertionError("Nonbinding caps changed the inherited interval")
    # Chung minh bang so rho^2 <= 1000 khac rho <= 1000.
    s_gain = rf.rf_interval(v, [.05, .95], {**loose, "element_power_gain_max": 1000.})["s_upper"]
    if not np.isclose(rf.rf_values(v, s_gain)["rho2"], 1000., rtol=2e-14):
        raise AssertionError("Power-gain boundary uses the wrong gain convention")
    if rf.rf_interval({**v, "kappa2": 0}, [.05, .95], profile)["ris_upper"] != .1:
        if abs(rf.rf_interval({**v, "kappa2": 0}, [.05, .95], profile)["ris_upper"] - .1) > 1e-14:
            raise AssertionError("No-distortion RF cap must reduce to s <= cap/P0")
    try:
        rf.rf_interval({**v, "kappa2": 10}, [.05, .95], profile)
    except ValueError:
        pass
    else:
        raise AssertionError("An uncertified monotonicity assumption was silently used")
    return {"exact_interval_grid_classifications": classifications, "boundary_checks": identities,
            "empty_domain_detected": True, "gain_squared_convention_verified": True}


def observer_checks(bounds, pilot, helper, dev):
    _, runtime, _, _ = helper.preflight(dev)
    modules = pilot.load_modules(helper, runtime)
    plan, archive = rf.read(rf.HERE / "rf_plan.json"), rf.read(dev / "plan.json")
    spec = plan["cases"][0]
    job = rf.jobs_for(plan)[spec["job_id"]]
    c, layout, bank, _ = pilot.generate_bank(dev, archive, modules, job, 256, [7, 8300, 2, 11072])
    c["total_dbm"] = spec["power_dbm"]
    c, _ = bounds.domain_config(c, "qos_bound", .01)
    state = rf.rf_state(c, layout, modules["metrics"])
    loose = {**plan["profile"], "alice_mean_rf_max_w": 1e6, "ris_mean_rf_max_w": 1e6, "element_power_gain_max": 1e12}
    interval = rf.rf_interval(state, c["bounds"]["s"], loose)
    other = deepcopy(c)
    other["bounds"]["s"] = [interval["s_lower"], interval["s_upper"]]
    order, outputs = modules["channels"].public_order(bank), []
    settings = modules["pso"].PSOSettings(**{**archive["pso_settings"], "swarm_size": 6, "sweeps": 4})
    for config, constrained in ((c, False), (other, True)):
        obj = pilot.make_objective(modules, config, layout, bank, order, .01, "with_covariance")
        obs = rf.ObservedObjective(obj, state, loose, constrained, settings.swarm_size)
        result, trace, trajectory, _ = pilot.run_one(modules, obs, spec["xi"] + .03, settings, [7, 11073])
        outputs.append((result, trace, trajectory))
    if outputs[0][2] != outputs[1][2] or outputs[0][1] != outputs[1][1]:
        raise AssertionError("Nonbinding RF constraints changed pbest/gbest or trajectory")
    obj = pilot.make_objective(modules, c, layout, bank, order, .01, "with_covariance")
    plain = modules["pso"].optimize(lambda z: obj.evaluate(z, spec["xi"] + .03), 3, settings,
                                   np.random.default_rng(np.random.SeedSequence([7, 11073])))
    observed = outputs[0][0]
    if not np.array_equal(plain.position, observed.position) or plain.history != observed.history:
        raise AssertionError("The passive observer changed the original PSO optimizer")
    # Hoan vi public co kiem tra roundtrip cung ca K=6 va can mb moi.
    roundtrips = 0
    rng = np.random.default_rng(11074)
    for k in range(2, 7):
        for _ in range(40):
            cfg = deepcopy(c); cfg["n_public"] = k
            cfg["requirements"]["qos_public"] = [.2] * k
            cfg, _ = bounds.domain_config(cfg, "qos_bound", .01)
            z = rng.uniform(size=k + 1)
            mb, public, s = modules["core"].decode_allocation(z, k, cfg["bounds"])
            order = rng.permutation(k)
            allocation, back = modules["core"].original_allocation(mb, public, s, order, cfg["bounds"])
            bmb, bp, bs = modules["core"].decode_allocation(back, k, cfg["bounds"])
            if abs(allocation[:-1].sum() - 1) > 2e-15 or not np.allclose(np.r_[mb, public, s], np.r_[bmb, bp, bs], rtol=0, atol=2e-15):
                raise AssertionError("Simplex or user-ID roundtrip failed")
            roundtrips += 1
    return {"passive_observer_matches_original_pso": True, "nonbinding_control_identical": True,
            "simplex_and_user_id_roundtrips": roundtrips}


def check_results(output, pilot, helper):
    output = Path(output).resolve()
    summary, manifest = rf.read(output / "summary.json"), rf.read(output / "manifest.json")
    if not summary["completed"] or summary["schema"] != rf.SCHEMA:
        raise AssertionError("Incomplete or wrong-schema results")
    if rf.digest(output / "manifest.json") != summary["manifest_sha256"]:
        raise AssertionError("Manifest hash changed")
    pilot.verify_freeze(output, summary["allocations_sha256"])
    rows, audits = [], []
    for spec in manifest["cases"]:
        search = pilot.committed(helper, output / "search" / (spec["job_id"] + ".json"))
        audit = pilot.committed(helper, output / "audit" / (spec["job_id"] + ".json"))
        if search is None or audit is None:
            raise AssertionError("Missing receipted bank group")
        audits.append(audit)
        for row in audit["rows"]:
            values, flags = rf.rf_checks(search["rf_state"], row["allocation"][-1], manifest["rf_profile"])
            if flags != row["rf_checks"] or any(values[k] != row[k] for k in values):
                raise AssertionError("Saved RF statistics do not recompute")
            raw = row
            communication = all(raw["point_checks_without_dep"].values()) and all(raw["bound_checks_without_dep"].values()) and raw["dep_lower"] >= row["xi"] and raw["dep_gamma_with_covariance"] >= row["xi"]
            passed = bool(communication and all(flags.values()))
            if passed != row["passed"] or communication != row["passed_communication"] or row["gated_bob_rate"] != (row["bob_rate"] if passed else 0.):
                raise AssertionError("Common joint checker or gated rate was applied inconsistently")
            if row["variant"] == "rf_limited" and not all(flags.values()):
                raise AssertionError("A constrained proposal violates an RF/gain cap")
            rows.append(row)
    recomputed = rf.table(rows, ("variant", "budget"))
    if recomputed != summary["by_variant_budget"] or sum(r["objective_evaluations"] for r in rows) != summary["objective_evaluations"]:
        raise AssertionError("Summary does not match the audit rows")
    if len(rows) != summary["new_pso_runs"]:
        raise AssertionError("PSO row count mismatch")
    return {"results_receipts_and_freeze_valid": True, "joint_pass_flags_recomputed": len(rows),
            "summary_recomputed": True, "bank_groups": len(audits)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, default=Path("results/step7h_development32"))
    p.add_argument("--bounds-tools", type=Path)
    p.add_argument("--covariance-tools", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    bounds, pilot, helper = rf.dependencies(a.bounds_tools, a.covariance_tools)
    result = {"completed": True, **numerical_checks(), **observer_checks(bounds, pilot, helper, a.development.resolve())}
    if a.results:
        result.update(check_results(a.results, pilot, helper))
    if a.output:
        target = a.output.resolve()
        protected = [a.development.resolve(), rf.HERE, Path(bounds.__file__).parent, Path(pilot.__file__).parent]
        if a.results:
            # Chi chap nhan ghi mot file moi trong output pilot dung schema.
            if target.parent != a.results.resolve() or target.name != "checks.json":
                raise ValueError("With --results, --output must be that folder's checks.json")
        elif any(target.is_relative_to(q) for q in protected):
            raise ValueError("Do not write checks into protected inputs/tools")
        helper.write_json(target, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
