"""S04. Chon s khi giu nguyen cac ty phan cong suat cua Alice."""
from dataclasses import dataclass
from math import isfinite, ulp

import numpy as np
from scipy.optimize import brentq

from .evaluator import Evaluator


@dataclass(frozen=True)
class Settings:
    xtol: float = 1.e-12
    max_backtracks: int = 24
    shrink: float = 0.5

    def __post_init__(self):
        if not 0. < self.xtol < 1. or not 0. < self.shrink < 1.:
            raise ValueError("xtol and shrink must be in (0, 1)")
        if type(self.max_backtracks) is not int or self.max_backtracks < 0:
            raise ValueError("max_backtracks must be a nonnegative integer")


@dataclass(frozen=True)
class Proposal:
    s: float
    mode: str
    slope_lower: float
    slope_upper: float
    slope_at_s: float
    derivative_calls: int


@dataclass(frozen=True)
class Result:
    allocation: tuple[float, ...]
    outcome: object
    proposal: Proposal
    stop: str
    trace: tuple[dict, ...]

    @property
    def evaluations(self):
        # Mot lan cham diem dau va mot lan cho moi buoc thu, tach khoi dao ham.
        return 1 + len(self.trace)

    @property
    def accepted(self):
        return self.stop == "accepted"


def _rate_derivative(ev, mb, s):
    """Dao ham cua R_b trung binh tren cung tap mau tim kiem."""
    # U_b = P_a*X_b / (sigma_r^2*Y_b + sigma_b^2/rho^2).
    # Thay P_a va rho^2 theo s, ta duoc U_b = C*s*(1-s) / (A*(1-s)+B*s).
    state = ev.state
    receiver = ev.rx[0] * state.n
    offset = receiver * state.noise_r_w / state.p0_w
    a = receiver / state.loss_ar + offset
    b = ev.noise[:, 0] + offset
    c = state.p0_w * ev.g[:, 0]
    numerator = c * s * (1. - s)
    denominator = a * (1. - s) + b * s

    # R = log2(1 + m_b*U_b/(1+kappa^2*U_b)). Rut gon truoc khi lay trung binh.
    # Tranh lay hieu hai toc do gan bang nhau khi R_b gan nhu phang.
    top = mb * c * (a * (1. - s)**2 - b * s**2)
    left = denominator + ev.kappa2 * numerator
    right = denominator + (ev.kappa2 + mb) * numerator
    return float(np.mean(top / (left * right)) / np.log(2.))


def _proposal(ev, mb, settings):
    """Toi da R_b tren doan dong cua Chuong 3, chua xet QoS, outage va DEP."""
    lo, hi = ev.domain.s.lower, ev.domain.s.upper
    slopes = {}

    # Brent co the hoi lai hai dau mut. Chi dem so lan tinh dao ham thuc su.
    def slope(s):
        if s not in slopes:
            value = _rate_derivative(ev, mb, s)
            if not isfinite(value):
                raise ArithmeticError("Non-finite derivative of Bob rate")
            slopes[s] = value
        return slopes[s]

    # U_b'' = -2*C*A*B / (A*(1-s)+B*s)^3 <= 0.
    # Toc do tang va lom theo U_b nen R_b'(s) khong tang.
    left, right = slope(lo), slope(hi)
    if lo == hi:
        point, mode = lo, "singleton"
    elif left <= 0.:
        point, mode = lo, "lower"
    elif right >= 0.:
        point, mode = hi, "upper"
    else:
        # Chi tim nghiem dao ham khi khoang co doi dau.
        point = brentq(slope, lo, hi, xtol=settings.xtol)
        mode = "brent"
    return Proposal(float(point), mode, left, right, slope(point), len(slopes))


def solve_fixed_m(ev: Evaluator, allocation, settings=Settings()) -> Result:
    """Nhan nghiem kha thi tu S03 hoac vong AO truoc. Chi thay doi s."""
    if not isinstance(ev, Evaluator) or ev.bank.role != "search":
        raise ValueError("S04 requires an S01 search evaluator")
    if not isinstance(settings, Settings):
        raise TypeError("Expected Settings")

    # Cham lai tren dung bo mau. Khong sua vector dau vao hay thu tu SIC.
    y = np.array(allocation, dtype=float, copy=True)
    initial = ev.evaluate_allocation(y)
    if not initial.feasible:
        raise ValueError("A feasible search allocation is required")
    original = tuple(y.tolist())
    start = original[-1]
    proposal = _proposal(ev, original[0], settings)
    trace = []
    stop = "backtrack_limit"
    alpha = 1.

    # Chi chan nhieu lam tron cua R_b, khong noi long bat ky rang buoc nao.
    gain_floor = 8 * ulp(initial.score)
    for _ in range(settings.max_backtracks + 1):
        # Thu dung dau mut neu nghiem de xuat nam tren bien.
        s = proposal.s if alpha == 1. else start + alpha * (proposal.s - start)
        if s == start:
            stop = "unchanged"
            break
        y[-1] = s

        # S01 tinh lai cong suat, SINR, QoS, SIC, outage va DEP Gamma.
        outcome = ev.evaluate_allocation(y)
        metrics = outcome.metrics
        failed = [key for key, v in metrics["violation_parts"].items() if v > 0.]
        improved = outcome.score - initial.score > gain_floor
        accept = outcome.feasible and improved
        trace.append(dict(alpha=alpha, s=s, rb=outcome.score, dep=metrics["dep_min"],
                          min_public_rate=min(metrics["public_rates_sic"]),
                          outage=metrics["bob_outage"], failed=failed,
                          violation=outcome.violation, accepted=accept))
        if accept:
            return Result(tuple(y.tolist()), outcome, proposal, "accepted", tuple(trace))

        # Ve gan diem dau, loi ich ve toc do khong tang them tren doan nay.
        if not improved:
            stop = "no_rate_gain"
            break
        # Khong gia su DEP hay xac suat gian doan don dieu theo s.
        alpha *= settings.shrink

    # Neu khong co buoc tot hon va kha thi, giu nguyen nghiem dau.
    return Result(original, initial, proposal, stop, tuple(trace))
