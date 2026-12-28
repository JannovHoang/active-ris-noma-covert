"""S05. Toi uu luan phien cac ty phan cua Alice va ty phan cap cho RIS."""
from dataclasses import dataclass
from math import isfinite

from .brent import Result as BrentResult, Settings as BrentSettings, solve_fixed_m
from .evaluator import Evaluator
from .initializer import Start, initialize
from .sca import Settings as ScaSettings, solve_fixed_s


@dataclass(frozen=True)
class Settings:
    max_rounds: int = 20
    rate_tol: float = 1.e-6
    allocation_tol: float = 1.e-6
    sca: ScaSettings = ScaSettings()
    brent: BrentSettings = BrentSettings()

    def __post_init__(self):
        if type(self.max_rounds) is not int or self.max_rounds < 1:
            raise ValueError("max_rounds must be a positive integer")
        if not isfinite(self.rate_tol) or self.rate_tol < 0.:
            raise ValueError("rate_tol must be finite and nonnegative")
        if not 0. <= self.allocation_tol <= 1.:
            raise ValueError("allocation_tol must be in [0, 1]")
        if not isinstance(self.sca, ScaSettings) or not isinstance(self.brent, BrentSettings):
            raise TypeError("Expected S03 and S04 settings")


@dataclass(frozen=True)
class Result:
    start: Start
    first: BrentResult | None
    last: BrentResult | None
    stop: str
    trace: tuple[dict, ...]

    @property
    def found(self):
        return self.last is not None

    @property
    def allocation(self):
        return self.last.allocation if self.found else None

    @property
    def outcome(self):
        return self.last.outcome if self.found else None

    @property
    def evaluations(self):
        # Dem ca cac lan cham lai diem dau cua moi khoi. Khong cong dao ham vao day.
        return self.start.evaluations + sum(r["sca_evaluations"] + r["brent_evaluations"]
                                            for r in self.trace)

    @property
    def derivative_calls(self):
        return sum(r["derivative_calls"] for r in self.trace)


def _check_step(before, after, block):
    # Hai bo giai da cham bang S01. Kiem tra giao dien ma khong cham lai lan nua.
    y, z = before.allocation, after.allocation
    fixed = (y[-1] == z[-1]) if block == "sca" else (y[:-1] == z[:-1])
    score = after.outcome
    if (not fixed or not score.feasible or score.violation != 0.
            or not isfinite(score.score) or score.score < before.outcome.score
            or (y != z and score.score == before.outcome.score)
            or tuple(score.metrics["allocation"]) != z):
        raise ArithmeticError(f"Invalid {block} step in AO")


def solve_ao(ev: Evaluator, settings=Settings()) -> Result:
    """Khoi tao mot lan, dung chung mau tim kiem va thu tu SIC cho moi vong AO."""
    if not isinstance(ev, Evaluator) or ev.bank.role != "search":
        raise ValueError("S05 requires an S01 search evaluator")
    if not isinstance(settings, Settings):
        raise TypeError("Expected AO settings")

    # S02 that bai chi co nghia la chua tim duoc diem dau kha thi.
    start = initialize(ev)
    if not start.found:
        return Result(start, None, None, "no_start", ())
    current = start
    first = None
    trace = []
    stop = "iteration_limit"

    for index in range(1, settings.max_rounds + 1):
        # S03 tinh lai U va nguong outage theo s cua vong truoc.
        sca = solve_fixed_s(ev, current.allocation, settings.sca)
        _check_step(current, sca, "sca")

        # S04 giu toan bo m vua tim duoc. Ca hai khoi deu co backtracking rieng.
        brent = solve_fixed_m(ev, sca.allocation, settings.brent)
        _check_step(sca, brent, "brent")
        if index == 1:
            # Vong dau chinh la moc S04. Khong chay lai hoac doc ket qua cu.
            first = brent

        # Tinh do thay doi sau ca hai khoi, ke ca khi mot khoi giu nguyen nghiem.
        old, new = current.allocation, brent.allocation
        gain = brent.outcome.score - current.outcome.score
        delta = max(abs(x - y) for x, y in zip(old, new))
        metrics = brent.outcome.metrics
        trace.append(dict(
            iteration=index, rb_before=current.outcome.score, rb_sca=sca.outcome.score,
            rb_after=brent.outcome.score, gain=gain, max_change=delta, allocation=new,
            dep=metrics["dep_min"], min_public_rate=min(metrics["public_rates_sic"]),
            outage=metrics["bob_outage"], sca_stop=sca.stop, sca_iterations=len(sca.trace),
            sca_updates=sca.updates, sca_evaluations=sca.evaluations,
            s_proposed=brent.proposal.s, proposal=brent.proposal.mode,
            derivative_calls=brent.proposal.derivative_calls, brent_stop=brent.stop,
            brent_evaluations=brent.evaluations,
            alpha=brent.trace[-1]["alpha"] if brent.accepted else 0.))
        current = brent

        # Khong suy ra toi uu toan cuc tu viec het buoc cai thien.
        if new == old:
            stop = "no_update"
            break
        if gain <= settings.rate_tol and delta <= settings.allocation_tol:
            stop = "tolerance"
            break

    return Result(start, first, current, stop, tuple(trace))
