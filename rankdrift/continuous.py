"""Post hoc simultaneous bands. Bootstrap approximation with deterministic bounds between knots."""

from itertools import combinations
import numpy as np
from .engine import P


def params(score, w, g):
    levels = np.unique(-score[w[0] > 0])
    ix = np.searchsorted(levels, -score)
    return len(levels), [(ix[t > 0], g[t > 0]) for t in w]


def bounds(info, Z, q, rate=P):
    if not (0 < rate < 1) or not np.isfinite(rate):
        raise ValueError("Specify a case fraction strictly between zero and one")
    L, parts = info

    def cdf(ix, cl):
        offset = np.arange(len(Z))[:, None] * (L + 1)
        v = np.bincount(
            (ix[None] + offset).ravel(),
            weights=Z[:, cl].ravel(),
            minlength=len(Z) * (L + 1),
        ).reshape(len(Z), L + 1)
        return v[:, :-1].cumsum(1) / v.sum(1, keepdims=True)

    r, a, b = [cdf(*t) for t in parts]
    num = np.diff(r, prepend=0, axis=1) * r
    base = r + (1 / rate - 1) * a
    delta = (1 / rate - 1) * (b - a)
    prev = num / (base + q[0] * delta).clip(min=1.0e-30)
    lo = []
    hi = []
    for x in q[1:]:
        v = num / (base + x * delta).clip(min=1.0e-30)
        lo.append(np.minimum(prev, v).sum(1))
        hi.append(np.maximum(prev, v).sum(1))
        prev = v
    return np.array(lo).T, np.array(hi).T


def allpairs(info, Z, q, rate=P):
    limits = [bounds(s, Z, q, rate=rate) for s in info]
    return np.stack(
        [
            np.stack([a[0] - b[1], a[1] - b[0]], axis=1)
            for a, b in combinations(limits, 2)
        ],
        axis=1,
    )
