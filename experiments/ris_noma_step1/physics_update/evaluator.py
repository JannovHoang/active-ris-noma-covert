"""Canonical cached search objective and independently recomputed audit."""
from copy import deepcopy
import numpy as np
from .allocations import decode, domain_checks, physical_vector, valid_order
from .moments import PairedMoments, willie_gamma
from .radio import RadioState, allocation_domain, rf_report
from .graph import profile_signature, scenario_signature


class AllocationEvaluator:
    def __init__(self, runtime, c, layout, bank, order, profile, search=False):
        self.runtime, self.c, self.layout, self.bank = runtime, deepcopy(c), layout, bank
        self.k = int(c["n_public"])
        self.order = valid_order(order, self.k)
        self.profile, self.search = deepcopy(profile), bool(search)
        self.domain = allocation_domain(c, layout, profile).require_nonempty()
        self.radio = RadioState.from_config(c, layout)
        # Cache mean/covariance mot lan moi bank, khong tinh lai tren moi particle.
        self.moments = PairedMoments.from_bank(bank, c.get("moment_ddof", 1))
        columns = np.r_[0, self.order + 1]
        self.g = bank.signal_gain_tilde[:, columns]
        self.q = bank.noise_gain_tilde[:, columns]
        dbm = np.r_[c["noise_dbm"]["bob"], np.asarray(c["noise_dbm"]["public"])[self.order]]
        self.receiver_noise = np.power(10., (dbm - 30.) / 10.)
        means = bank.signal_gain_tilde.mean(axis=0)
        self.layout_eligible = bool(means[0] > means[1:-1].max())

    def evaluate_allocation(self, allocation, xi):
        y = physical_vector(allocation, self.k)
        if not np.isfinite(xi) or not 0 < xi < 1:
            raise ValueError("Require original DEP target 0 < xi < 1")
        dep_target = float(xi + self.profile["dep_search_margin"] if self.search else xi)
        if dep_target >= 1:
            raise ValueError("Search DEP target must be below one")
        req = self.c["requirements"]
        qos = np.asarray(req["qos_public"])[self.order] + (self.profile["qos_search_margin"] if self.search else 0.)
        mb, mp, s = y[0], y[1:-1][self.order], y[-1]
        powers, rf = rf_report(self.radio, s, self.profile)
        pa, rho2, k2 = powers["pa_nominal_w"], powers["rho2"], self.c["kappa"] ** 2
        U = pa * self.g / (self.radio.noise_r_w * self.q + self.receiver_noise[None, :] / rho2)
        A = mb + np.cumsum(mp[::-1])[::-1] - mp + k2
        gamma_b = mb * U[:, 0] / (k2 * U[:, 0] + 1)
        # Monotone theo U: min decoder tuong duong thay U bang min chat luong kenh.
        weakest = np.minimum(U[:, 0, None], np.minimum.accumulate(U[:, 1:][:, ::-1], axis=1)[:, ::-1])
        rates = np.log2(1 + mp * weakest / (A * weakest + 1))
        public_mean = rates.mean(axis=0)
        thresholds = np.expm1(np.log(2.) * np.asarray(req["target_public"])[self.order])
        threshold_b = float(np.expm1(np.log(2.) * req["target_bob"]))
        margins, margin_b = mp - thresholds * A, mb - threshold_b * k2
        positive = bool(np.all(margins > 0) and margin_b > 0)
        tau = float(max(np.max(thresholds / margins), threshold_b / margin_b)) if positive else np.inf
        outage = float(np.mean(U[:, 0] < tau))
        optimum, moments = willie_gamma(self.c, self.layout, powers, mb, self.moments, self.runtime.module("dep"))
        domains = domain_checks(y, self.domain)
        # Vi pham duoc chuan hoa theo target; simplex da duoc decoder bao dam.
        violations = {
            "dep": max(0., dep_target - optimum["dep_min"]) / dep_target,
            "public_qos": float(np.sum(np.maximum(0., qos - public_mean) / np.maximum(qos, 1e-15))),
            "bob_outage": max(0., outage - req["outage_bob_max"]) / req["outage_bob_max"],
            "sic_margin": 0. if positive else 1., "layout": 0. if self.layout_eligible else 1.,
            "rf": float(sum(not ok for ok in rf.values())),
            "domain": float(sum(not ok for ok in domains.values()))}
        total = float(sum(violations.values()))
        info = {"schema": "physics_update_v1", "allocation_original_id": y.tolist(),
                "allocation_sic_order": {"mb": float(mb), "public": mp.tolist(), "s": float(s)},
                "bob_mean_rate_bit_s_hz": float(np.log2(1 + gamma_b).mean()),
                "public_mean_rate_bit_s_hz": public_mean.tolist(), "bob_outage_estimate": outage,
                "dep_min": optimum["dep_min"], "lambda_star_w": float(optimum["shift_star_w"] +
                    10. ** ((self.c["noise_dbm"]["willie"] - 30.) / 10.)),
                "outage_margin_bob": float(margin_b), "outage_margins_public": margins.tolist(),
                "outage_ceiling_margins_positive": positive, "layout_eligible": self.layout_eligible,
                "qos_target_sic": qos.tolist(), "dep_target_used": dep_target, "original_dep_target": float(xi),
                "search_margins_applied": self.search, "power": powers, "rf_checks": rf,
                "domain_checks": domains, "normalized_violations": violations,
                "gamma_moments": moments, "gamma_optimum": optimum,
                "constraints": {"feasible_under_gamma_sample_model": total == 0}}
        return self.runtime.module("pso").Outcome(info["bob_mean_rate_bit_s_hz"], total, total == 0, info)

    def evaluate(self, position, xi):
        # PSO truyen xi GOC; lop nay tu cong margin dung mot lan neu search=True.
        return self.evaluate_allocation(decode(position, self.order, self.domain), xi)


def assess_allocation(runtime, c, layout, bank, order, allocation, xi, profile, family_size, alpha):
    """Recompute samples without trusting the search objective or its pass flag."""
    k, order = c["n_public"], valid_order(order, c["n_public"])
    y = physical_vector(allocation, k)
    # Evaluator cu chi duoc dung cho SINR/rate/outage, KHONG goi Gamma baseline cu.
    summary, samples = runtime.module("stable_assessment").evaluate_candidate(c, layout, bank, order,
                                                                                 y[0], y[1:-1][order], y[-1])
    state = RadioState.from_config(c, layout)
    powers, rf = rf_report(state, y[-1], profile)
    paired = PairedMoments.from_bank(bank, c.get("moment_ddof", 1))
    optimum, moments = willie_gamma(c, layout, powers, y[0], paired, runtime.module("dep"))
    a1 = (1 + c["kappa"] ** 2) * powers["pa_nominal_w"] / (layout.loss_ar * float(layout.loss_ru[-1]))
    b = state.noise_r_w / float(layout.loss_ru[-1])
    x, z = samples["xw"], samples["yw"]
    # Giu nguyen cap fading X,Y; khong tron Y sang realization khac.
    samples["z0_willie"], samples["z1_willie"] = (1 - y[0]) * a1 * x + b * z, a1 * x + b * z
    summary["dep_min"] = optimum["dep_min"]
    summary["constraints"] = runtime.module("evaluator").constraint_report(summary, xi)
    screen = runtime.module("validation").statistical_screen(c, summary, samples, order, xi, family_size, alpha)
    point = {n: bool(v) for n, v in summary["constraints"]["checks"].items() if n != "covertness_gamma"}
    bounds = {n: bool(v) for n, v in screen["checks"].items() if n not in ("dep_uniform_lower_ge_xi", "gamma_sample_model_checks")}
    communication = bool(all(point.values()) and all(bounds.values()) and optimum["dep_min"] >= xi and screen["dep_uniform_lower"] >= xi)
    domain = domain_checks(y, allocation_domain(c, layout, profile))
    passed = bool(communication and all(rf.values()) and all(domain.values()))
    raw = {"schema": "physics_update_v1", "allocation_original_id": y.tolist(), "order": order.tolist(),
           "original_dep_target": float(xi), "physics_profile_sha256": profile_signature(profile),
           "scenario_sha256": scenario_signature(c, layout, order, xi, profile),
           "bob_rate": summary["bob_mean_rate_bit_s_hz"], "dep_gamma": optimum["dep_min"],
           "dep_empirical": screen["dep_empirical_min"], "dep_lower": screen["dep_uniform_lower"],
           "public_mean_rate_sic": summary["public_mean_rate_bit_s_hz"],
           "public_rate_lower_sic": screen["public_rate_lower_sic_order"],
           "bob_outage": summary["bob_outage_estimate"], "bob_outage_upper": screen["bob_outage_upper"],
           "point_checks_without_dep": point, "bound_checks_without_dep": bounds, "constants": screen["constants"],
           **powers, "rf_checks": rf, "domain_checks": domain, "gamma_moments": moments,
           "passed_communication": communication, "passed_rf": bool(all(rf.values())), "passed": passed,
           "gated_bob_rate": summary["bob_mean_rate_bit_s_hz"] if passed else 0.}
    return raw

