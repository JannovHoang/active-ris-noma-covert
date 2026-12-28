"""S02. Tim diem khoi tao kha thi tren tap mau tim kiem cua S01."""
from dataclasses import dataclass
from math import floor

import numpy as np
from scipy.optimize import brentq

from physics_update.v2.radio import powers
from .evaluator import Evaluator


# Chi thu cac gia tri du phong neu chua tim duoc diem kha thi.
S_FRACTIONS = (0.5, 0.75, 0.25, 1.0)
MAX_HALVINGS = 8


@dataclass(frozen=True)
class FixedS:
    """U_b, U yeu nhat cua tung luong va nguong gian doan tai mot s."""
    s: float
    bob: np.ndarray
    weakest: np.ndarray
    cutoff: float


@dataclass(frozen=True)
class Start:
    """Khong tra ve nghiem vi pham khi het luot thu."""
    allocation: tuple[float, ...] | None
    outcome: object | None
    attempts: tuple[dict, ...]
    rate_calls: int

    @property
    def found(self):
        return self.allocation is not None

    @property
    def evaluations(self):
        return sum(row["evaluated"] for row in self.attempts)


def outage_cutoff(bob, limit):
    """Nguong B lon nhat sao cho ty le U_b < B khong vuot qua limit."""
    u = np.asarray(bob, dtype=float)
    if (u.ndim != 1 or not u.size or not 0. <= limit < 1.
            or not np.all(np.isfinite(u) & (u >= 0.))):
        raise ValueError("Invalid Bob samples or outage limit")
    # Cho phep r mau loi. Chi so r dem tu 0 la mau nho thu r+1.
    r = floor(u.size * limit)
    # So sanh ty le giong S01 khi phep nhan lam tron gan so nguyen.
    if (r + 1) / u.size <= limit:
        r += 1
    elif r / u.size > limit:
        r -= 1
    return float(np.partition(u, r)[r])


def fixed_s(ev: Evaluator, s: float) -> FixedS:
    """Moi hang cua weakest ung voi mot luong theo thu tu SIC."""
    if ev.bank.role != "search":
        raise ValueError("Initialization requires search samples")
    if not ev.domain.s.lower <= s <= ev.domain.s.upper:
        raise ValueError("RIS share outside the Chapter 3 domain")

    # Sau khi sap thu tu, cot 0 la Bob, cac cot con lai la C_pi_j.
    p = powers(ev.state, s)
    u = p["pa_nominal_w"] * ev.g / (ev.noise + ev.rx[None, :] / p["rho2"])
    bob = u[:, 0].copy()
    # Luong j phai giai ma duoc tai Bob va cac vi tri j,...,K trong tung mau.
    tail = np.minimum.accumulate(u[:, :0:-1], axis=1)[:, ::-1]
    weakest = np.ascontiguousarray(np.minimum(bob[:, None], tail).T)
    bob.setflags(write=False)
    weakest.setflags(write=False)
    return FixedS(float(s), bob, weakest, outage_cutoff(bob, ev.outage_max))


def _public_shares(ev, channels, mb):
    """Tinh nguoc tu K ve 1 de biet tong can nhieu con lai o moi buoc."""
    remaining = 1. - mb
    interference = mb + ev.kappa2
    shares = np.empty(ev.k)
    calls = 0
    for j in range(ev.k - 1, -1, -1):
        # d_j >= t_j / cutoff bao dam gian doan chung tai Bob dung gioi han.
        needed = float(ev.t_public[j] * (interference + 1. / channels.cutoff))
        if needed > remaining:
            return None, calls, "sic_budget"

        # Khi I_j co dinh, toc do trung binh tang theo cong suat luong j.
        u = channels.weakest[j]
        slope = u / (1. + interference * u)
        target = ev.qos_target[j] * np.log(2.)

        def gap(share):
            nonlocal calls
            calls += 1
            return float(np.log1p(share * slope).mean() - target)

        # Brent chi tim nghiem cua phuong trinh QoS tren khoang doi dau.
        if gap(needed) < 0.:
            if gap(remaining) < 0.:
                return None, calls, "qos_budget"
            needed = brentq(gap, needed, remaining, xtol=1.e-14, rtol=1.e-13)
        shares[j] = needed
        remaining -= needed
        interference += needed

    # Nhan cung he so >= 1 cho cac luong cong khai khong lam giam SINR.
    # m_b va nhieu khong tang, trong khi ca tin hieu va can nhieu cong khai cung tang.
    shares *= (1. - mb) / shares.sum()
    public = np.empty(ev.k)
    public[ev.order] = shares
    return public, calls, None


def _bob_trials(lower, upper):
    # Bat dau o trung diem. Thu hep khoang cach toi can duoi khi that bai.
    # Khong suy ra tinh don dieu cua DEP Gamma tu cac lan thu.
    previous = None
    for step in range(MAX_HALVINGS + 1):
        mb = lower + (upper - lower) * 0.5 ** (step + 1)
        if mb != previous:
            yield mb
        previous = mb
    if lower != previous:
        yield lower


def initialize(ev: Evaluator) -> Start:
    """Lay diem dau tien duoc S01 chap nhan, khong dung PSO hay mang hoc may."""
    if not isinstance(ev, Evaluator) or ev.bank.role != "search":
        raise ValueError("Use an S01 evaluator on search samples")
    attempts = []
    rate_calls = 0
    interval = ev.domain.s
    points = (interval.upper if f == 1. else interval.map(f) for f in S_FRACTIONS)
    for s in dict.fromkeys(points):
        ch = fixed_s(ev, s)
        row = dict(s=s, cutoff=ch.cutoff, evaluated=False)
        if ch.cutoff == 0.:
            attempts.append(dict(row, reason="zero_cutoff"))
            continue

        # Giao can Chuong 3 voi dieu kien giai ma luong an tren tap mau.
        min_bob = ev.t_bob * ev.kappa2 + ev.t_bob / ch.cutoff
        low = max(ev.domain.mb.lower, min_bob)
        high = ev.domain.mb.upper
        if low > high:
            attempts.append(dict(row, reason="bob_budget"))
            continue

        for mb in _bob_trials(low, high):
            public, calls, reason = _public_shares(ev, ch, mb)
            rate_calls += calls
            if public is None:
                attempts.append(dict(row, mb=mb, reason=reason))
                continue

            # S01 quyet dinh tinh kha thi, ke ca DEP Gamma voi bien du phong.
            y = np.r_[mb, public, s]
            outcome = ev.evaluate_allocation(y)
            parts = outcome.metrics["violation_parts"]
            why = [name for name, amount in parts.items() if amount > 0.]
            attempts.append(dict(row, mb=mb, evaluated=True, reason="+".join(why) or "accepted",
                                 dep=outcome.metrics["dep_min"], violation=outcome.violation))
            if outcome.feasible:
                return Start(tuple(y.tolist()), outcome, tuple(attempts), rate_calls)

    # Het luot thu khong phai la chung minh mien kha thi rong.
    return Start(None, None, tuple(attempts), rate_calls)
