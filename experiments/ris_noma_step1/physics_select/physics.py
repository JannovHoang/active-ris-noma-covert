"""Cached assessment with the existing simulator and confidence formulas."""
from copy import deepcopy
import time
import numpy as np
from physics_update.allocations import decode, encode, physical_vector, domain_checks
from physics_update.evaluator import AllocationEvaluator
from physics_update.graph import profile_signature, scenario_signature
from physics_update.moments import PairedMoments, willie_gamma
from physics_update.radio import RadioState, allocation_domain, rf_report
from physics_data.design import root_seed
from .io import identity


def entropy(runtime, job, plan, role, seed=0, index=0):
    return [root_seed(runtime), job["layout_id"], job["n_public"], plan["streams"][role], int(seed), int(index)]


def context(runtime, job, plan, role):
    fields = entropy(runtime, job, plan, role)
    t = time.perf_counter()
    c, layout, bank, _ = runtime.context(job, plan[role + "_samples"], fields)
    return c, layout, bank, {"role": role, "entropy": fields, "samples": c["n_fading"],
                            "seconds": time.perf_counter() - t}


class CachedAssessment:
    def __init__(self, runtime, c, layout, bank, order, profile):
        self.runtime, self.c, self.layout, self.bank = runtime, c, layout, bank
        self.order, self.profile = np.asarray(order, int), profile
        columns = np.r_[0, 1 + self.order]
        self.g, self.q = bank.signal_gain_tilde[:, columns], bank.noise_gain_tilde[:, columns]
        self.x, self.y = np.abs(bank.h_tilde[:, -1]) ** 2, np.abs(bank.g_scalar_tilde[:, -1]) ** 2
        self.moments = PairedMoments.from_xy(self.x, self.y, c.get("moment_ddof", 1))
        means = bank.signal_gain_tilde.mean(0)
        self.eligible = bool(means[0] > means[1:-1].max())
        self.noise = np.power(10., (np.r_[c["noise_dbm"]["bob"], np.asarray(c["noise_dbm"]["public"])[self.order]] - 30) / 10)
        self.cases = {}

    def assess(self, row, allocation, family, alpha):
        c, order, runtime = deepcopy(self.c), self.order, self.runtime
        c["total_dbm"] = row["power_dbm"]
        xi, k, profile = row["xi"], c["n_public"], self.profile
        a = physical_vector(allocation, k)
        if row["power_dbm"] not in self.cases:
            self.cases[row["power_dbm"]] = (RadioState.from_config(c, self.layout), allocation_domain(c, self.layout, profile))
        radio, domain = self.cases[row["power_dbm"]]
        power, rf = rf_report(radio, a[-1], profile)
        pa, rho2, k2 = power["pa_nominal_w"], power["rho2"], c["kappa"] ** 2
        mb, mp = a[0], a[1:-1][order]
        U = pa * (rho2 * self.g) / (radio.noise_r_w * (rho2 * self.q) + self.noise[None, :])
        A = mb + np.cumsum(mp[::-1])[::-1] - mp + k2
        # min gamma(U) = gamma(min U): cung phep SIC, bo tensor 3 chieu lap lai.
        weakest = np.minimum(U[:, 0, None], np.minimum.accumulate(U[:, 1:][:, ::-1], axis=1)[:, ::-1])
        rates = np.log2(1 + mp * weakest / (A * weakest + 1))
        gamma_b = mb * U[:, 0] / (k2 * U[:, 0] + 1)
        req = c["requirements"]
        thresholds = np.expm1(np.log(2.) * np.asarray(req["target_public"])[order])
        threshold_b = float(np.expm1(np.log(2.) * req["target_bob"]))
        margins, margin_b = mp - thresholds * A, mb - threshold_b * k2
        positive = bool(np.all(margins > 0) and margin_b > 0)
        tau = float(max(np.max(thresholds / margins), threshold_b / margin_b)) if positive else np.inf
        failures = U[:, 0] < tau
        public_mean = rates.mean(0)
        outage = float(failures.mean())
        optimum, moments = willie_gamma(c, self.layout, power, mb, self.moments, runtime.module("dep"))
        summary = {"allocation_sic_order": {"mb": float(mb), "public": mp.tolist(), "s": float(a[-1])},
            "dep_min": optimum["dep_min"], "qos_pass_per_public": (public_mean >= np.asarray(req["qos_public"])[order]).tolist(),
            "bob_outage_point_estimate_pass": bool(outage <= req["outage_bob_max"]),
            "outage_ceiling_margins_positive": positive, "bob_strongest_mean_gain_this_bank": self.eligible}
        summary["constraints"] = runtime.module("evaluator").constraint_report(summary, xi)
        a1 = (1 + k2) * pa / (self.layout.loss_ar * float(self.layout.loss_ru[-1]))
        b = radio.noise_r_w / float(self.layout.loss_ru[-1])
        # X,Y giu cap chung; rho2 duoc tinh vao ca hai gia thuyet nhu core.
        xw, yw = rho2 * self.x, rho2 * self.y
        samples = {"public_rates": rates, "bob_outage": failures,
                   "z0_willie": (1 - mb) * a1 * xw + b * yw, "z1_willie": a1 * xw + b * yw}
        screen = runtime.module("validation").statistical_screen(c, summary, samples, order, xi, family, alpha)
        point = {n: bool(v) for n, v in summary["constraints"]["checks"].items() if n != "covertness_gamma"}
        bounds = {n: bool(v) for n, v in screen["checks"].items()
                  if n not in ("dep_uniform_lower_ge_xi", "gamma_sample_model_checks")}
        communication = bool(all(point.values()) and all(bounds.values()) and optimum["dep_min"] >= xi
                             and screen["dep_uniform_lower"] >= xi)
        domains = domain_checks(a, domain)
        passed = bool(communication and all(rf.values()) and all(domains.values()))
        bob_rate = float(np.log2(1 + gamma_b).mean())
        return {"schema": "physics_update_v1", "allocation_original_id": a.tolist(), "order": order.tolist(),
            "original_dep_target": float(xi), "physics_profile_sha256": profile_signature(profile),
            "scenario_sha256": scenario_signature(c, self.layout, order, xi, profile),
            "bob_rate": bob_rate, "dep_gamma": optimum["dep_min"], "dep_empirical": screen["dep_empirical_min"],
            "dep_lower": screen["dep_uniform_lower"], "public_mean_rate_sic": public_mean.tolist(),
            "public_rate_lower_sic": screen["public_rate_lower_sic_order"], "bob_outage": outage,
            "bob_outage_upper": screen["bob_outage_upper"], "point_checks_without_dep": point,
            "bound_checks_without_dep": bounds, "constants": screen["constants"], **power,
            "rf_checks": rf, "domain_checks": domains, "gamma_moments": moments,
            "passed_communication": communication, "passed_rf": bool(all(rf.values())), "passed": passed,
            "gated_bob_rate": bob_rate if passed else 0.}


def pso_run(runtime, objective, row, job, plan, method, seed, budget, warm=None):
    module = runtime.module("pso")
    config = deepcopy(runtime.plan["pso_settings"])
    config["sweeps"] = budget // config["swarm_size"]
    settings = module.PSOSettings(**config)
    index = int(row["scenario_id"].rsplit("c", 1)[1])
    initial_fields = entropy(runtime, job, plan, "initial", seed, index)
    motion_fields = entropy(runtime, job, plan, "pso", seed, index)
    initial = np.random.default_rng(np.random.SeedSequence(initial_fields)).uniform(size=(settings.swarm_size, objective.k + 1))
    paired = identity(initial.tolist())
    if warm is not None:
        initial[0] = encode(warm, objective.order, objective.domain)
        np.testing.assert_allclose(decode(initial[0], objective.order, objective.domain), warm, atol=2e-14, rtol=0)
    calls = {"evaluations": 0, "rf_violations": 0, "domain_violations": 0}

    def evaluate(z):
        value = objective.evaluate(z, row["xi"])
        calls["evaluations"] += 1
        calls["rf_violations"] += int(not all(value.metrics["rf_checks"].values()))
        calls["domain_violations"] += int(not all(value.metrics["domain_checks"].values()))
        return value

    t = time.perf_counter()
    result = module.optimize(evaluate, objective.k + 1, settings,
                            np.random.default_rng(np.random.SeedSequence(motion_fields)), initial_positions=initial)
    if result.evaluations != budget or calls != {"evaluations": budget, "rf_violations": 0, "domain_violations": 0}:
        raise ArithmeticError("PSO budget or RF/domain mismatch")
    return {"id": f"{row['scenario_id']}_{method}_p{seed}_b{budget}", "method": method, "pso_seed": seed,
            "budget": budget, "allocation_original_id": decode(result.position, objective.order, objective.domain).tolist(),
            "normalized_position": result.position.tolist(), "objective_evaluations": result.evaluations,
            "bounded_counters": calls, "paired_random_swarm_sha256": paired,
            "initial_swarm_sha256": identity(initial.tolist()), "motion_entropy": motion_fields,
            "initial_entropy": initial_fields, "warm_start": warm is not None,
            "search_feasible": result.outcome.feasible, "search_bob_rate": result.outcome.score,
            "search_violation": result.outcome.violation, "history": result.history,
            "seconds": time.perf_counter() - t}
