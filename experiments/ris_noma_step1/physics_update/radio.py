"""Nominal budget, mean H1 RF, and certified scenario-dependent intervals."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import numpy as np
from scipy.optimize import brentq


def read_profile(path=None):
    p = Path(path) if path else Path(__file__).with_name("config.json")
    profile = json.loads(p.read_text(encoding="utf-8-sig"))
    if profile.get("schema") != "physics_update_v1":
        raise ValueError("Unsupported physics profile schema")
    for key in ("ris_mean_rf_max_w", "element_power_gain_max", "rf_numerical_rtol"):
        if not np.isfinite(profile[key]) or profile[key] <= 0:
            raise ValueError(f"Invalid {key}")
    cap = profile["alice_mean_rf_max_w"]
    if cap is not None and (not np.isfinite(cap) or cap <= 0):
        raise ValueError("Alice cap must be positive, or null when explicitly disabled")
    if profile.get("covariance") != "full_paired" or not profile.get("retain_design_intervals"):
        raise ValueError("This version requires full covariance and retained design intervals")
    for key in ("dep_search_margin", "qos_search_margin"):
        if not np.isfinite(profile[key]) or profile[key] < 0:
            raise ValueError(f"Invalid {key}")
    return profile


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    @property
    def status(self):
        return "positive_width" if self.upper > self.lower else "singleton" if self.upper == self.lower else "empty"

    def require_nonempty(self):
        if self.status == "empty":
            raise ValueError("Empty physical allocation domain")
        return self

    def map(self, z):
        self.require_nonempty()
        if not np.isfinite(z) or not 0 <= z <= 1:
            raise ValueError("Normalized coordinate must be in [0,1]")
        return self.lower + (self.upper - self.lower) * float(z)

    def inverse(self, value):
        self.require_nonempty()
        if not np.isfinite(value) or not self.lower - 1e-13 <= value <= self.upper + 1e-13:
            raise ValueError("Allocation outside the current physical interval")
        if self.status == "singleton":
            return 0.5  # Mot diem van la mien hop le; toa do tu do khong anh huong ket qua.
        return float(np.clip((value - self.lower) / (self.upper - self.lower), 0., 1.))

    def to_dict(self):
        return {**asdict(self), "status": self.status}


@dataclass(frozen=True)
class RadioState:
    p0_w: float
    kappa2: float
    n: int
    loss_ar: float
    noise_r_w: float

    @classmethod
    def from_config(cls, c, layout):
        # P0 van theo budget danh dinh cu; khong doi sang budget DC.
        p0 = 10. ** ((float(c["total_dbm"]) - 30.) / 10.) - c["n_ris"] * sum(c["circuit_w"].values())
        state = cls(float(p0), float(c["kappa"] ** 2), int(c["n_ris"]), float(layout.loss_ar),
                    float(10. ** ((c["noise_dbm"]["ris"] - 30.) / 10.)))
        if not all(np.isfinite(x) and x > 0 for x in (state.p0_w, state.n, state.loss_ar, state.noise_r_w)):
            raise ValueError("Positive finite budget, RIS size, path loss and noise required")
        if not np.isfinite(state.kappa2) or state.kappa2 < 0:
            raise ValueError("Invalid kappa")
        return state

    def powers(self, s):
        if not np.isfinite(s) or not 0 <= s <= 1:
            raise ValueError("s must be in [0,1]")
        pa, pr = (1 - s) * self.p0_w, s * self.p0_w
        rho2 = pr / (self.n * (pa / self.loss_ar + self.noise_r_w))
        return {"p0_w": self.p0_w, "pa_nominal_w": float(pa), "pr_nominal_w": float(pr),
                "rho2": float(rho2), "rho": float(np.sqrt(rho2)),
                "alice_mean_rf_w": float((1 + self.kappa2) * pa),
                "ris_mean_rf_w": float(rho2 * self.n * ((1 + self.kappa2) * pa / self.loss_ar + self.noise_r_w))}


@dataclass(frozen=True)
class Domain:
    mb: Interval
    s: Interval
    diagnostics: dict

    def require_nonempty(self):
        self.mb.require_nonempty()
        self.s.require_nonempty()
        return self

    def to_dict(self):
        return {"mb": self.mb.to_dict(), "s": self.s.to_dict(), "diagnostics": self.diagnostics}

    def array(self):
        self.require_nonempty()
        return np.asarray([[self.mb.lower, self.mb.upper], [self.s.lower, self.s.upper]], dtype=np.float64)


def allocation_domain(c, layout, profile):
    state = RadioState.from_config(c, layout)
    mblo, mbhi = map(float, c["bounds"]["mb"])
    lo, hi = map(float, c["bounds"]["s"])
    if not 0 <= mblo <= mbhi < 1 or not 0 < lo <= hi < 1:
        raise ValueError("Invalid inherited design intervals")
    qos = np.asarray(c["requirements"]["qos_public"], float)
    if qos.shape != (c["n_public"],) or not np.all(np.isfinite(qos)) or np.any(qos < 0):
        raise ValueError("Invalid original public QoS")
    # Can mb dung QoS goc; KHONG tu dong cong bien search 0.01 vao day.
    qos_cap = (1 + state.kappa2) * np.exp2(-qos.sum()) - state.kappa2
    derivative_lower = 1 - state.kappa2 * hi / (4 * (1 - hi))
    if derivative_lower <= 0:
        raise ValueError("RIS monotonicity not certified; a union-of-intervals solver is required")
    ca, cr, gain = (profile[k] for k in ("alice_mean_rf_max_w", "ris_mean_rf_max_w", "element_power_gain_max"))
    if not all(np.isfinite(x) and x > 0 for x in (cr, gain)) or (ca is not None and (not np.isfinite(ca) or ca <= 0)):
        raise ValueError("Invalid RF/gain caps")
    alice_lower = lo if ca is None else 1 - ca / ((1 + state.kappa2) * state.p0_w)
    gain_upper = gain * state.n * (state.p0_w + state.loss_ar * state.noise_r_w) / (state.p0_w * (state.loss_ar + gain * state.n))
    if state.powers(hi)["ris_mean_rf_w"] <= cr:
        ris_upper = hi
    else:
        # Giai dung mean RF cua RIS, bao gom distortion, tren mien da chung minh don dieu.
        ris_upper = float(brentq(lambda s: state.powers(s)["ris_mean_rf_w"] - cr, 0., hi,
                                xtol=5e-15, rtol=4 * np.finfo(float).eps))
    s_upper = min(hi, gain_upper, ris_upper)
    return Domain(Interval(mblo, min(mbhi, float(qos_cap))), Interval(max(lo, alice_lower), s_upper),
                  {"qos_mb_cap": float(qos_cap), "alice_s_lower": float(alice_lower),
                   "gain_s_upper": float(gain_upper), "ris_s_upper": ris_upper,
                   "ris_derivative_lower_over_p0": derivative_lower,
                   "rf_profile_id": profile["profile_id"], "mb_requirement": "original_public_mean_qos"})


def rf_report(state, s, profile):
    p, tol = state.powers(float(s)), profile["rf_numerical_rtol"]
    # Dung sai nay chi bu sai so float64, khong phai bien an toan vat ly.
    ca = profile["alice_mean_rf_max_w"]
    flags = {"alice_rf": ca is None or p["alice_mean_rf_w"] <= ca * (1 + tol),
             "ris_rf": p["ris_mean_rf_w"] <= profile["ris_mean_rf_max_w"] * (1 + tol),
             "gain": p["rho2"] <= profile["element_power_gain_max"] * (1 + tol)}
    return p, {k: bool(v) for k, v in flags.items()}

