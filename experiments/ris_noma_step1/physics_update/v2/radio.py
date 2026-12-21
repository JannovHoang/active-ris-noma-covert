"""Cận phân bổ, kiểm tra công suất và hiệu chỉnh sau dự đoán."""
import numpy as np

from ..radio import RadioState, Interval, Domain
from ..allocations import physical_vector
from .scenario import P


def allocation_domain(c, layout):
    state = RadioState.from_config(c, layout)
    p0, n, loss, noise = state.p0_w, state.n, state.loss_ar, state.noise_r_w
    maximum = P["rho2_max"]
    # Pa=(1-s)P0, Pr=sP0. Méo gộp chỉ đi vào SINR và tín hiệu quan sát.
    alice = 1. - P["alice_max_w"] / p0
    ris = P["ris_max_w"] / p0
    gain = maximum * n * (p0 + loss * noise) / (p0 * (loss + maximum * n))
    low, high = max(0., alice), min(1., ris, gain)
    req = c["requirements"]
    qos = np.asarray(req["qos_public"], dtype=np.float64)
    if qos.shape != (c["n_public"],) or not np.all(np.isfinite(qos) & (qos >= 0)):
        raise ValueError("Invalid public rate requirements")
    lower = float(state.kappa2 * np.expm1(np.log(2.) * req["target_bob"]))
    cap = float((1. + state.kappa2) * np.exp2(-qos.sum()) - state.kappa2)
    # 0<s<1, mb>lower, mb<0.5. Không dịch các cận đóng do công suất và QoS.
    eps = P["open_endpoint_shift"]
    mb = Interval(lower + eps, .5 - eps if cap >= .5 else cap)
    s = Interval(eps if low == 0. else low, 1. - eps if high == 1. else high)
    return Domain(mb, s, dict(s_L=low, s_U=high, alice_lower=alice, ris_upper=ris,
                              gain_upper=gain, mb_L=lower, qos_upper=cap))


def with_power(c, layout, dbm):
    if not P["power_dbm_range"][0] <= dbm <= P["power_dbm_range"][1]:
        raise ValueError("Power outside the operating range")
    c = dict(c, total_dbm=float(dbm))
    d = allocation_domain(c, layout).require_nonempty()
    c["bounds"] = dict(mb=[d.mb.lower, d.mb.upper], s=[d.s.lower, d.s.upper])
    return c


def powers(state, s):
    if not 0 < s < 1:
        raise ValueError("Need 0 < s < 1")
    pa = (1. - s) * state.p0_w
    pr = s * state.p0_w
    rho2 = pr / (state.n * (pa / state.loss_ar + state.noise_r_w))
    return {"p0_w": state.p0_w, "pa_nominal_w": float(pa), "pr_nominal_w": float(pr),
            "rho2": float(rho2), "rho": float(np.sqrt(rho2))}


def physical_checks(p, y, domain):
    # Chỉ bù làm tròn số học cho đầu mút đóng. Dấu nghiêm được xét riêng.
    mb, s = float(y[0]), float(y[-1])
    tol = 32 * np.finfo(float).eps
    return {
        "simplex": bool(np.all(y[:-1] >= 0) and abs(y[:-1].sum() - 1) <= 1e-12),
        "mb": bool(domain.mb.lower - tol <= mb <= domain.mb.upper + tol and
                   domain.diagnostics["mb_L"] < mb < .5 and mb < y[1:-1].sum()),
        "s": bool(domain.s.lower - tol <= s <= domain.s.upper + tol and 0 < s < 1),
        "alice": bool(p["pa_nominal_w"] <= P["alice_max_w"] * (1 + tol)),
        "ris": bool(p["pr_nominal_w"] <= P["ris_max_w"] * (1 + tol)),
        "element": bool(p["rho2"] <= P["rho2_max"] * (1 + tol))
    }


def calibrated(allocation, delta, bounds):
    """Giảm phần Bob một lần. Bảo toàn s, tổng và tỷ lệ giữa các luồng công khai."""
    if delta not in P["deltas"]:
        raise ValueError("Unknown correction")
    y = physical_vector(allocation, len(allocation) - 2).copy()
    old = float(y[0])
    if not bounds[0][0] - 1e-14 <= old <= bounds[0][1] + 1e-14 or old >= .5:
        raise ValueError("Bob share outside the prediction domain")
    if not bounds[1][0] - 1e-14 <= y[-1] <= bounds[1][1] + 1e-14:
        raise ValueError("RIS share outside the prediction domain")
    if delta:
        y[0] = max(bounds[0][0], old - delta)
        y[1:-1] *= (1. - y[0]) / (1. - old)
    return physical_vector(y, len(y) - 2)
