"""Cached paired Willie moments; covariance is retained for both hypotheses."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PairedMoments:
    mean: np.ndarray
    covariance: np.ndarray
    ddof: int
    samples: int

    @classmethod
    def from_xy(cls, x, y, ddof=0):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if type(ddof) is not int or ddof not in (0, 1) or x.ndim != 1 or x.shape != y.shape or len(x) < 2:
            raise ValueError("Need paired vectors and ddof in {0,1}")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or np.any(x < 0) or np.any(y < 0):
            raise ValueError("Willie power factors must be finite and nonnegative")
        xy = np.column_stack([x, y])
        mean = xy.mean(axis=0)
        centered = xy - mean
        cov = centered.T @ centered / (len(x) - ddof)
        mean.setflags(write=False)
        cov.setflags(write=False)
        return cls(mean, cov, ddof, len(x))

    @classmethod
    def from_bank(cls, bank, ddof=0):
        return cls.from_xy(np.abs(bank.h_tilde[:, -1]) ** 2, np.abs(bank.g_scalar_tilde[:, -1]) ** 2, ddof)

    def combine(self, a, b, rho2):
        if not all(np.isfinite(v) and v > 0 for v in (a, b, rho2)):
            raise ValueError("Positive finite coefficients and rho-squared required")
        w = np.asarray([a, b])
        mean = float(rho2 * (w @ self.mean))
        # w^T Cov w gom ca 2*a*b*Cov(X,Y); rho2**2 chinh la rho^4.
        variance = float(rho2 ** 2 * (w @ self.covariance @ w))
        if not np.isfinite(mean) or not np.isfinite(variance) or mean <= 0 or variance <= 0:
            raise ValueError("Degenerate moments require a separate distribution, not an epsilon Gamma")
        return mean, variance


def willie_gamma(c, layout, powers, mb, moments, dep):
    a1 = (1 + c["kappa"] ** 2) * powers["pa_nominal_w"] / (layout.loss_ar * float(layout.loss_ru[-1]))
    b = 10. ** ((c["noise_dbm"]["ris"] - 30.) / 10.) / float(layout.loss_ru[-1])
    laws, records = [], []
    for a in ((1 - mb) * a1, a1):
        mu, variance = moments.combine(a, b, powers["rho2"])
        law = dep.fit_gamma(mu, variance)
        laws.append(law)
        records.append({"mean_w": mu, "variance_w2": variance, "shape": law.shape, "scale_w": law.scale_w,
                        "covariance_term_w2": float(powers["rho2"] ** 2 * 2 * a * b * moments.covariance[0, 1])})
    optimum = dep.minimize_gamma_dep(*laws)
    return optimum, {"model": "full_paired_covariance_gamma_approximation", "ddof": moments.ddof,
                     "sample_count": moments.samples, "xy_mean": moments.mean.tolist(),
                     "xy_covariance": moments.covariance.tolist(), "h0": records[0], "h1": records[1]}

