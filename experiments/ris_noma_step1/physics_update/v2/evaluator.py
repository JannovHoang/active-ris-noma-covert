"""Tìm kiếm bằng Gamma. Chấm độc lập bằng các mẫu fading ghép cặp."""
import numpy as np

from ..allocations import decode, physical_vector, valid_order
from ..moments import PairedMoments, willie_gamma
from ..radio import RadioState
from .radio import allocation_domain, physical_checks, powers, with_power
from .scenario import P, PROFILE, rank_report


def empirical_min(v0, v1):
    """Đếm chính xác tại các điểm nhảy, gom các giá trị bằng nhau trước khi so sánh."""
    a, b = np.asarray(v0, float), np.asarray(v1, float)
    if a.ndim != 1 or not a.size or a.shape != b.shape or not np.all(
            np.isfinite(a) & np.isfinite(b) & (b >= a) & (a >= 0)):
        raise ValueError("Invalid paired Willie powers")
    n = len(a)
    v = np.concatenate((a, b))
    order = v.argsort(kind="stable")
    ordered = v[order]
    # count(H0>lambda)+count(H1<=lambda) khởi đầu ở n.
    totals = n + np.cumsum(np.where(order < n, -1, 1), dtype=np.int64)
    ends = np.r_[ordered[:-1] != ordered[1:], True]
    totals[~ends] = 2*n + 1
    i = int(totals.argmin())
    threshold = float(ordered[i])
    false_alarm = int(np.count_nonzero(a > threshold))
    miss = int(np.count_nonzero(b <= threshold))
    if false_alarm + miss != totals[i] or totals[i] > n:
        raise ArithmeticError("Empirical detector count mismatch")
    return dict(dep_min=(false_alarm + miss)/n, lambda_w=threshold,
                pfa=false_alarm/n, pmd=miss/n, sample_count=n)


def decisions(physical, sic, rates, qos, outage, outage_max, dep, xi):
    """Cùng một tiêu chuẩn cho chọn nhãn, kiểm định nhãn và so sánh phương pháp."""
    return {**physical, "sic": bool(sic), "public_qos": bool(np.all(np.asarray(rates) >= qos)),
            "bob_outage": bool(outage <= outage_max), "dep": bool(dep >= xi)}


class Evaluator:
    def __init__(self, rt, c, layout, bank, order, case):
        self.k = k = c["n_public"]
        if bank.key[:4] != (P["root_seed"], c["layout_id"], k, P["streams"][bank.role]):
            raise ValueError("Channel samples belong to another case")
        if bank.role == "screen" or len(bank.h_tilde) != P["samples"][bank.role]:
            raise ValueError("Invalid channel role or sample count")
        self.c = with_power(dict(c, n_fading=len(bank.h_tilde)), layout, case["power_dbm"])
        self.rt, self.layout, self.bank, self.case = rt, layout, bank, dict(case)
        self.order = valid_order(order, k).copy()
        self.order.setflags(write=False)
        self.xi = float(case["xi"])
        if not 0 < self.xi < 1 - P["dep_search_margin"]:
            raise ValueError("Invalid DEP target")
        if bank.role == "search" and not np.array_equal(self.order, rt.module("channels").public_order(bank)):
            raise ValueError("SIC order must come from the search bank")
        self.state = RadioState.from_config(self.c, layout)
        self.domain = allocation_domain(self.c, layout).require_nonempty()
        self.moments = PairedMoments.from_bank(bank, self.c["moment_ddof"])
        self.dep = rt.module("dep")
        self.outcome = rt.module("pso").Outcome
        cols = np.r_[0, 1 + self.order]
        self.g = bank.signal_gain_tilde[:, cols]
        self.noise = self.state.noise_r_w * bank.noise_gain_tilde[:, cols]
        db = self.c["noise_dbm"]
        self.rx = np.power(10., (np.r_[db["bob"], np.asarray(db["public"])[self.order]] - 30.)/10.)
        self.w_noise = 10.**((db["willie"] - 30.)/10.)
        req = self.c["requirements"]
        self.qos = np.asarray(req["qos_public"])[self.order]
        self.t_public = np.expm1(np.log(2.) * np.asarray(req["target_public"])[self.order])
        self.t_bob = float(np.expm1(np.log(2.) * req["target_bob"]))
        self.outage_max = req["outage_bob_max"]
        self.rank = rank_report(bank)  # chỉ ghi nhận, không sàng lọc lại
        self.kappa2 = self.state.kappa2

    def _gamma(self, p, mb):
        return willie_gamma(self.c, self.layout, p, mb, self.moments, self.dep)

    def _search_metrics(self, y, p):
        """Lấy máy thu yếu nhất ở từng mẫu nhờ SINR tăng theo U."""
        mb, mp = y[0], y[1:-1][self.order]
        u = p["pa_nominal_w"] * self.g / (self.noise + self.rx[None, :] / p["rho2"])
        a = mb + np.cumsum(mp[::-1])[::-1] - mp + self.kappa2
        weakest = np.minimum(u[:, 0, None], np.minimum.accumulate(u[:, :0:-1], axis=1)[:, ::-1])
        rates = np.log2(1. + mp * weakest / (1. + a * weakest)).mean(axis=0)
        rb = float(np.log2(1. + mb * u[:, 0] / (1. + self.kappa2 * u[:, 0])).mean())
        residual, db = mp - self.t_public * a, mb - self.t_bob * self.kappa2
        sic = bool(np.all(residual > 0.) and db > 0.)
        boundary = max(float(np.max(self.t_public / residual)), self.t_bob / db) if sic else np.inf
        outage = float(np.mean(u[:, 0] < boundary))
        return rb, rates, outage, sic

    def evaluate(self, z):
        if self.bank.role != "search":
            raise ValueError("Search can only access its own fading bank")
        y = decode(z, self.order, self.domain)
        p = powers(self.state, y[-1])
        flags = physical_checks(p, y, self.domain)
        rb, rates, outage, sic = self._search_metrics(y, p)
        gamma, _ = self._gamma(p, y[0])
        target = self.xi + P["dep_search_margin"]
        qos = self.qos + P["qos_search_margin"]
        deviation = (max(0., target - gamma["dep_min"]) / target
                     + float((np.maximum(0., qos - rates) / qos).sum())
                     + max(0., outage - self.outage_max) / self.outage_max
                     + float(not sic) + sum(not ok for ok in flags.values()))
        detail = dict(allocation=y.tolist(), dep_min=gamma["dep_min"],
                      lambda_w=gamma["shift_star_w"] + self.w_noise,
                      public_rates_sic=rates.tolist(), bob_outage=outage,
                      dep_target=target, qos_target=qos.tolist(), sic=sic, physical=flags)
        return self.outcome(rb, deviation, deviation == 0., detail)

    def _direct_metrics(self, y, p):
        """Tính trực tiếp từng bước SIC, độc lập với cận tương đương dùng trong PSO."""
        mb, mp = y[0], y[1:-1][self.order]
        u = p["pa_nominal_w"] * p["rho2"] * self.g / (p["rho2"] * self.noise + self.rx)
        bob = mb * u[:, 0] / (1. + self.kappa2 * u[:, 0])
        failed = bob < self.t_bob
        sic = bool(mb > self.kappa2 * self.t_bob)
        rates = []
        for j, share in enumerate(mp):
            interference = mb + mp[j+1:].sum() + self.kappa2
            sic &= bool(share > self.t_public[j] * interference)
            receivers = np.column_stack((u[:, 0], u[:, j+1:]))
            sinr = share * receivers / (1. + interference * receivers)
            failed |= sinr[:, 0] < self.t_public[j]
            rates.append(float(np.min(np.log2(1. + sinr), axis=1).mean()))
        return float(np.log2(1. + bob).mean()), np.array(rates), float(failed.mean()), sic

    def observations(self, y):
        """Công suất tại Willie tính bằng W, gồm cả nền nhiễu máy thu."""
        p = powers(self.state, y[-1])
        signal = (1. + self.kappa2) * p["pa_nominal_w"] * self.bank.signal_gain_tilde[:, -1]
        noise = self.state.noise_r_w * self.bank.noise_gain_tilde[:, -1]
        return (p["rho2"] * ((1. - y[0]) * signal + noise) + self.w_noise,
                p["rho2"] * (signal + noise) + self.w_noise)

    def assess(self, allocation):
        if self.bank.role in ("search", "screen"):
            raise ValueError("Independent samples are required for assessment")
        y = physical_vector(allocation, self.k)
        p = powers(self.state, y[-1])
        flags = physical_checks(p, y, self.domain)
        rb, rates, outage, sic = self._direct_metrics(y, p)
        gamma, _ = self._gamma(p, y[0])
        emp = empirical_min(*self.observations(y))
        checks = decisions(flags, sic, rates, self.qos, outage, self.outage_max, emp["dep_min"], self.xi)
        return dict(profile=PROFILE, layout_id=self.c["layout_id"], k=self.k, **self.case,
                    role=self.bank.role, entropy=self.bank.key, samples=emp["sample_count"],
                    order=self.order.tolist(), allocation=y.tolist(), bob_rate=rb,
                    public_rates_sic=rates.tolist(), bob_outage=outage, power=p, rank=self.rank,
                    dep_empirical=emp["dep_min"], lambda_empirical_w=emp["lambda_w"],
                    pfa=emp["pfa"], pmd=emp["pmd"], dep_gamma=gamma["dep_min"],
                    lambda_gamma_w=gamma["shift_star_w"] + self.w_noise,
                    gamma_minus_empirical=gamma["dep_min"] - emp["dep_min"],
                    checks=checks, failed=[key for key, ok in checks.items() if not ok],
                    passed=all(checks.values()))
