"""Aggregate forecast of a change in standardized average precision. No per-record outputs."""

from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

P = 902 / 24792
R = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dense(x):
    return np.unique(x, return_inverse=True)[1]


def strata(g, y):
    n = np.bincount(g)
    k = np.bincount(g, weights=y)
    return np.stack([y * (k[g] < n[g]), (1 - y) * (k[g] > 0), 1.0 * (k[g] == 0)])


def expected(g, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    all0 = np.exp(np.bincount(g, weights=np.log1p(-p)))[g]
    all1 = np.exp(np.bincount(g, weights=np.log(p)))[g]
    w = np.stack([p - all1, 1 - p - all0, all0])
    w[:2, np.bincount(g)[g] == 1] = 0.0
    return w.clip(min=0)


def estimand(scores, w, rate=P):
    if not (0 < rate < 1) or not np.isfinite(rate):
        raise ValueError("Specify a case fraction strictly between zero and one")
    total = w.sum(1)
    if min(total) <= 0:
        raise ValueError("Missing stratum")
    result = []
    for k in scores:
        r, u, v = [np.bincount(k, weights=z).cumsum() / n for z, n in zip(w, total)]
        base = r + (1 / rate - 1) * u
        change = (1 / rate - 1) * (v - u)
        x = r * np.diff(r, prepend=0)
        result.append(
            np.array(
                [
                    np.sum(x / base.clip(min=1e-30)),
                    np.sum(x / (base + 0.5 * change).clip(min=1e-30)),
                    np.sum(-0.5 * x * change / base.clip(min=1.0e-30) ** 2),
                ]
            )
        )
    d = result[0] - result[1]
    return np.array([d[1] - d[0], d[2], d[0], d[1]])


def features(g, a, b):
    t = []
    for s in (a, b):
        r = rankdata(s) / (len(s) + 1)
        u = -np.log1p(-r)
        t.extend([u, np.maximum(0, u - 2.3), np.maximum(0, u - 4.6)])
    t.extend([t[0] * t[3] / 3, np.log(np.bincount(g)[g])])
    return np.array(t).T


def logistic(x, y, z):
    if np.unique(y).size < 2:
        return np.full(len(z), float(np.mean(y)))
    m = LogisticRegression(C=1, solver="lbfgs", max_iter=200, tol=1e-6).fit(x, y)
    return expit(z @ m.coef_[0] + m.intercept_[0])


def orders(a, b):
    return [dense(-np.asarray(f, dtype=float)) for f in (a, b)]


def actual(g, y, a, b, rate=P):
    return estimand(orders(a, b), strata(dense(g), np.asarray(y, float)), rate=rate)


def forecast(source, target, rate=P):
    g, y, a, b = source
    h, c, d = target
    g = dense(g)
    h = dense(h)
    gg = np.r_[g, h + g.max() + 1]
    X = features(gg, np.r_[a, c], np.r_[b, d])
    x, z = X[: len(g)], X[len(g) :]
    t = strata(g, y)
    s = orders(a, b)
    u = orders(c, d)
    direct = estimand(s, t, rate=rate)
    output = dict(
        zero=0.0, direct=direct[0], linear=direct[1], quarter=0.25 * direct[0]
    )
    domain = logistic(X, np.arange(len(gg)) >= len(g), x).clip(0.001, 0.999)
    ratio = (domain / (1 - domain) * len(g) / len(h)).clip(0.1, 10)
    output["odds"] = estimand(s, t * ratio, rate=rate)[0]
    p = logistic(x, y, z)
    output["product"] = estimand(u, expected(h, p), rate=rate)[0]
    return output
