"""S03. Toi uu cac ty phan tai Alice bang SCA khi giu nguyen s."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .evaluator import Evaluator
from .initializer import fixed_s


@dataclass(frozen=True)
class Settings:
    max_iterations: int = 30
    max_backtracks: int = 24
    shrink: float = 0.5
    mb_tol: float = 1.e-7

    def __post_init__(self):
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if type(self.max_backtracks) is not int or self.max_backtracks < 0:
            raise ValueError("max_backtracks must be a nonnegative integer")
        if not 0. < self.shrink < 1. or not 0. < self.mb_tol < 1.:
            raise ValueError("shrink and mb_tol must be in (0, 1)")


@dataclass(frozen=True)
class Result:
    allocation: tuple[float, ...]
    outcome: object
    stop: str
    trace: tuple[dict, ...]
    evaluations: int

    @property
    def updates(self):
        return sum(row["accepted"] for row in self.trace)


def _tails(y, order):
    # x[0] = 1, x[j] la phan con lai sau j buoc SIC, x[K] = m_b.
    a = y[1:-1][order]
    return np.r_[1., y[0] + np.cumsum(a[::-1])[::-1][1:], y[0]]


def _allocation(x, order, s):
    # Gan tung luong ve dung ma nguoi dung truoc khi goi S01.
    public = np.empty(len(order))
    public[order] = x[:-1] - x[1:]
    return np.r_[x[-1], public, s]


def _qos_cap(previous, anchor, u, kappa2, target):
    """Giai bat dang thuc QoS sau khi thay log thu hai bang tiep tuyen."""
    # F(x) = mean(log(1 + (x + kappa^2)*u)), R_j = (F(x[j-1])-F(x[j]))/log(2).
    # F lom nen F(anchor) + F'(anchor)*(x[j]-anchor) la can tren cua F(x[j]).
    weight = u / (1. + (anchor + kappa2) * u)
    slope = float(weight.mean())
    if not isfinite(slope) or slope <= 0.:
        raise ArithmeticError("No positive channel slope for a required public stream")

    # Tinh F(previous) - F(anchor) bang log1p de tranh tru hai so gan nhau.
    gain = float(np.log1p((previous - anchor) * weight).mean())
    return anchor + (gain - target * np.log(2.)) / slope


def _proposal(ev, channel, x):
    """Toi da x[K] voi QoS xap xi va rang buoc gian doan. DEP duoc xet sau."""
    if not isfinite(channel.cutoff) or channel.cutoff <= 0.:
        raise ValueError("A positive Bob cutoff is required")
    c = ev.kappa2 + 1. / channel.cutoff
    lower = max(ev.domain.mb.lower, ev.t_bob * c)
    upper = ev.domain.mb.upper
    z = np.empty_like(x)
    z[0] = 1.

    # Moi can tren deu tang theo z[j-1]. Chon z[j] lon nhat lan luot
    # se cho z[K] lon nhat cua bai toan con truoc khi ap can m_b.
    for j in range(1, ev.k + 1):
        i = j - 1
        qos = _qos_cap(z[i], x[j], channel.weakest[i], ev.kappa2, ev.qos_target[i])
        # z[i]-z[j] >= t_j*(z[j]+kappa^2+1/U_cut) bao dam SIC va outage.
        reliable = (z[i] - ev.t_public[i] * c) / (1. + ev.t_public[i])
        cap = min(z[i], qos, reliable)
        if not isfinite(cap) or cap < x[j] - 1.e-12:
            raise ArithmeticError("The feasible anchor violates its SCA model")
        # Tai diem tiep xuc, chi bu sai so lam tron cua cong thuc tuong duong.
        z[j] = max(x[j], cap)

    # Neu cham tran Bob, noi suy hai diem cua mien loi de giu du QoS.
    if z[-1] > upper:
        fraction = (upper - x[-1]) / (z[-1] - x[-1])
        z = x + fraction * (z - x)
        z[-1] = upper
    if z[-1] < lower - 1.e-12:
        raise ArithmeticError("Bob target cannot be reached at this s")
    return z


def solve_fixed_s(ev: Evaluator, allocation, settings=Settings()) -> Result:
    """Nhan y kha thi tu S02 hoac vong AO truoc. Chi dung mau tim kiem."""
    if not isinstance(ev, Evaluator) or ev.bank.role != "search":
        raise ValueError("S03 requires an S01 search evaluator")
    if not isinstance(settings, Settings):
        raise TypeError("Expected Settings")

    # Kiem tra lai tren dung tinh huong hien tai, khong tin diem so luu san.
    y = np.array(allocation, dtype=float, copy=True)
    best = ev.evaluate_allocation(y)
    evaluations = 1
    if not best.feasible:
        raise ValueError("A feasible search allocation is required")
    s = float(y[-1])
    channel = fixed_s(ev, s)
    trace = []
    stop = "iteration_limit"
    first_alpha = 1.

    for iteration in range(1, settings.max_iterations + 1):
        # Voi s co dinh, R_b tang theo m_b. Moi vong lap doi diem tuyen tinh hoa.
        x = _tails(y, ev.order)
        z = _proposal(ev, channel, x)
        gap = float(z[-1] - x[-1])
        row = dict(iteration=iteration, mb_before=float(x[-1]), mb_proposed=float(z[-1]),
                   rb_before=best.score, accepted=False, trials=[])
        trace.append(row)
        if gap <= settings.mb_tol:
            stop = "proposal_tolerance"
            break

        # Khong gia su DEP Gamma don dieu. S01 cham lai tung ung vien day du.
        alpha = first_alpha
        for _ in range(settings.max_backtracks + 1):
            if alpha * gap <= settings.mb_tol:
                stop = "step_tolerance"
                break
            trial = z if alpha == 1. else x + alpha * (z - x)
            candidate = _allocation(trial, ev.order, s)
            score = ev.evaluate_allocation(candidate)
            evaluations += 1
            improved = score.score > best.score and candidate[0] > y[0]
            row["trials"].append(dict(alpha=alpha, mb=float(candidate[0]), rb=score.score,
                                      dep=score.metrics["dep_min"], violation=score.violation))
            if score.feasible and improved:
                # Chi cap nhat khi moi rang buoc deu dat va R_b tang.
                y, best = candidate, score
                row.update(accepted=True, mb_after=float(y[0]), rb_after=best.score,
                           allocation=y.tolist(), alpha=alpha)
                # Thu tang lai mot muc o vong sau de giam so lan thu lai tu dau.
                first_alpha = min(1., alpha / settings.shrink)
                break
            alpha *= settings.shrink
        else:
            stop = "backtrack_limit"

        # Neu tat ca buoc deu bi tu choi, tra ve diem kha thi gan nhat.
        if not row["accepted"]:
            break
        if y[0] >= ev.domain.mb.upper:
            stop = "mb_upper"
            break

    return Result(tuple(y.tolist()), best, stop, tuple(trace), evaluations)
