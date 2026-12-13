"""One ID-aware simplex decoder for PSO, labels, and neural proposals."""
import numpy as np


def valid_order(order, k):
    a = np.asarray(order)
    if a.shape != (k,) or not np.issubdtype(a.dtype, np.integer) or not np.array_equal(np.sort(a), np.arange(k)):
        raise ValueError("order must be a permutation of original public-user indices")
    return a.astype(int)


def physical_vector(values, k):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (k + 2,) or not np.all(np.isfinite(a)):
        raise ValueError("Allocation must contain finite [mb, public-by-ID..., s]")
    if np.any(a[:-1] < 0) or not 0 <= a[0] < 1 or not 0 < a[-1] < 1 or abs(a[:-1].sum() - 1) > 1e-12:
        raise ValueError("Invalid simplex or s; no silent physical repair")
    return a.copy()


def decode(position, order, domain):
    k = len(order)
    order = valid_order(order, k)
    z = np.asarray(position, dtype=np.float64)
    if z.shape != (k + 1,) or not np.all(np.isfinite(z)) or np.any((z < 0) | (z > 1)):
        raise ValueError("PSO coordinates must be K+1 numbers in [0,1]")
    mb, s = domain.mb.map(z[0]), domain.s.map(z[-1])
    cuts = np.r_[0., np.sort(z[1:-1]), 1.]
    public = np.empty(k, dtype=np.float64)
    # Doan cat theo SIC duoc gan tra lai dung ID nguoi dung.
    public[order] = (1 - mb) * np.diff(cuts)
    return physical_vector(np.r_[mb, public, s], k)


def encode(values, order, domain):
    k = len(order)
    order = valid_order(order, k)
    a = physical_vector(values, k)
    cuts = np.cumsum(a[1:-1][order])[:-1] / (1 - a[0])
    return np.r_[domain.mb.inverse(a[0]), np.clip(cuts, 0., 1.), domain.s.inverse(a[-1])]


def domain_checks(values, domain):
    a = np.asarray(values, float)
    tol = 1e-13
    return {"mb_interval": bool(domain.mb.lower - tol <= a[0] <= domain.mb.upper + tol),
            "s_interval": bool(domain.s.lower - tol <= a[-1] <= domain.s.upper + tol)}

