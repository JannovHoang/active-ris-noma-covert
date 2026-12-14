"""Cold-start original PSO and independent saved-assessment verification."""
from copy import deepcopy
import time
import numpy as np
from physics_update.allocations import decode, domain_checks, encode
from physics_update.evaluator import AllocationEvaluator, assess_allocation
from physics_update.radio import allocation_domain, RadioState, rf_report
from .design import counts, geometry, root_seed
from .storage import read, identity


def entropy(runtime, job, plan, role, seed=0, index=0):
    return [root_seed(runtime), job["layout_id"], job["n_public"], plan["streams"][role], int(seed), int(index)]


def context(runtime, job, plan, role):
    fields = entropy(runtime, job, plan, role)
    started = time.perf_counter()
    c, layout, bank, metadata = runtime.context(job, plan[role + "_samples"], fields)
    return c, layout, bank, {"role": role, "entropy": fields, "samples": c["n_fading"],
                            "seconds": time.perf_counter() - started}


def pso(runtime, objective, case, job, plan, seed):
    module = runtime.module("pso")
    inherited = deepcopy(runtime.plan["pso_settings"])
    inherited["sweeps"] = plan["pso_budget"] // inherited["swarm_size"]
    settings = module.PSOSettings(**inherited)
    fields = entropy(runtime, job, plan, "pso", seed, case["case_index"])
    initial_fields = entropy(runtime, job, plan, "initial", seed, case["case_index"])
    initial = np.random.default_rng(np.random.SeedSequence(initial_fields)).uniform(
        size=(settings.swarm_size, objective.k + 1))
    counters = {"evaluations": 0, "rf_violations": 0, "domain_violations": 0}

    def observed(z):
        result = objective.evaluate(z, case["xi"])
        counters["evaluations"] += 1
        counters["rf_violations"] += int(not all(result.metrics["rf_checks"].values()))
        counters["domain_violations"] += int(not all(result.metrics["domain_checks"].values()))
        return result

    started = time.perf_counter()
    # Kernel, van toc random va lich inertia duoc giu nguyen; khong nap mang cu.
    result = module.optimize(observed, objective.k + 1, settings,
                            np.random.default_rng(np.random.SeedSequence(fields)), initial_positions=initial)
    if result.evaluations != plan["pso_budget"] or counters["evaluations"] != plan["pso_budget"] or counters["rf_violations"] or counters["domain_violations"]:
        raise ArithmeticError("PSO budget/domain/RF verification failed")
    y = decode(result.position, objective.order, objective.domain)
    np.testing.assert_allclose(decode(encode(y, objective.order, objective.domain), objective.order, objective.domain), y, atol=2e-14, rtol=0)
    return {"seed": seed, "allocation_original_id": y.tolist(), "normalized_position": result.position.tolist(),
            "objective_evaluations": result.evaluations, "bounded_counters": counters,
            "search_feasible": result.outcome.feasible, "search_violation": result.outcome.violation,
            "search_bob_rate": result.outcome.score, "search_dep_gamma": result.outcome.metrics["dep_min"],
            "pso_entropy": fields, "initial_entropy": initial_fields,
            "initial_swarm_sha256": identity(initial.tolist()), "history": result.history,
            "seconds": time.perf_counter() - started}


def assess(runtime, c, layout, bank, order, allocation, xi, manifest, role):
    return assess_allocation(runtime, c, layout, bank, order, allocation, xi, manifest["profile"],
                             manifest["counts"][role + "_family_size"], manifest["counts"]["alpha_per_group_and_role"])


def verify_assessment(runtime, c, layout, order, allocation, xi, value, manifest, role):
    from physics_update.graph import profile_signature, scenario_signature
    profile, plan = manifest["profile"], manifest["plan"]
    if (value["allocation_original_id"] != allocation or value["order"] != order
            or value["original_dep_target"] != xi or value["schema"] != "physics_update_v1"
            or value["physics_profile_sha256"] != profile_signature(profile)
            or value["scenario_sha256"] != scenario_signature(c, layout, order, xi, profile)):
        raise ValueError("Assessment identity does not match frozen scenario/allocation")
    constants = runtime.module("validation").family_constants(
        plan[role + "_samples"], manifest["counts"][role + "_family_size"], c["n_public"],
        manifest["counts"]["alpha_per_group_and_role"])
    if value["constants"] != constants:
        raise ValueError("Assessment confidence family differs from the declared plan")
    state, domain = RadioState.from_config(c, layout), allocation_domain(c, layout, profile)
    powers, rf = rf_report(state, allocation[-1], profile)
    domains = domain_checks(allocation, domain)
    if value["rf_checks"] != rf or value["domain_checks"] != domains:
        raise ValueError("RF/domain flags disagree with independent recomputation")
    for key, expected in powers.items():
        np.testing.assert_allclose(value[key], expected, rtol=2e-13, atol=0)
    np.testing.assert_allclose(value["dep_lower"], max(0., value["dep_empirical"] - constants["dep_subtraction"]), atol=1e-14, rtol=0)
    qos = np.asarray(c["requirements"]["qos_public"])[order]
    if bool(value["point_checks_without_dep"]["public_average_qos"]) != bool(np.all(np.asarray(value["public_mean_rate_sic"]) >= qos)):
        raise ValueError("Public point QoS flag disagrees with stored rates")
    a = np.asarray(allocation, float)
    mp = a[1:-1][order]
    interference = a[0] + np.cumsum(mp[::-1])[::-1] - mp + c["kappa"] ** 2
    caps = np.log1p(mp / interference) / np.log(2)
    lower = np.maximum(0., np.asarray(value["public_mean_rate_sic"]) - caps * constants["rate_fraction_subtraction"])
    np.testing.assert_allclose(value["public_rate_lower_sic"], lower, rtol=2e-13, atol=2e-14)
    req = c["requirements"]
    threshold = np.expm1(np.log(2.) * np.asarray(req["target_public"])[order])
    positive = bool(np.all(mp - threshold * interference > 0) and a[0] - np.expm1(np.log(2.) * req["target_bob"]) * c["kappa"] ** 2 > 0)
    sample_count = plan[role + "_samples"]
    failures = int(round(value["bob_outage"] * sample_count))
    np.testing.assert_allclose(value["bob_outage"], failures / sample_count, atol=1e-14, rtol=0)
    upper = runtime.module("validation").binomial_upper(failures, sample_count, constants["outage_alpha_per_candidate"])
    np.testing.assert_allclose(value["bob_outage_upper"], upper, rtol=2e-13, atol=2e-14)
    expected_flags = {"public_mean_rate_lower_ge_qos": bool(np.all(lower >= qos)),
                      "bob_outage_upper_le_limit": bool(upper <= req["outage_bob_max"]),
                      "positive_sic_ceiling_margins": positive}
    if value["bound_checks_without_dep"] != expected_flags:
        raise ValueError("QoS/outage/SIC confidence flags disagree with numerical values")
    if (value["point_checks_without_dep"]["bob_outage_point_estimate"] != (value["bob_outage"] <= req["outage_bob_max"])
            or value["point_checks_without_dep"]["positive_sic_ceiling_margins"] != positive):
        raise ValueError("Outage/SIC point flags disagree with recomputation")
    communication = bool(all(value["point_checks_without_dep"].values()) and all(value["bound_checks_without_dep"].values())
                         and value["dep_gamma"] >= xi and value["dep_lower"] >= xi)
    passed = bool(communication and all(rf.values()) and all(domains.values()))
    if (communication, all(rf.values()), passed) != (value["passed_communication"], value["passed_rf"], value["passed"]):
        raise ValueError("Joint pass flags disagree with recomputation")
    if value["gated_bob_rate"] != (value["bob_rate"] if passed else 0.):
        raise ValueError("Gated rate is inconsistent")
