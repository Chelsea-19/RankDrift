"""Two forecasts of a change in aggregate average precision, plus baselines."""

from forecast10 import predict
from engine import dense, features, logistic, orders, expected, estimand
from scipy.stats import rankdata
import numpy as np


def percentile(a):
    return rankdata(a) / (len(a) + 1)


def forecasts(d):
    g, h = d["g"], d["h"]
    a, b, c, e = map(percentile, [d["a"], d["b"], d["c"], d["e"]])
    y = d["y"]
    X = features(np.r_[dense(g), dense(h) + len(g)], np.r_[a, c], np.r_[b, e])

    def fit(j):
        return logistic(X[: len(g), j : j + 3], y, X[len(g) :, j : j + 3])

    u, v = fit(0), fit(3)

    def project(p):
        return float(estimand(orders(c, e), expected(dense(h), p))[0])

    x = predict((g, y, a, b), (h + len(g), c, e))
    if abs(project(u) - x["single"]) >= 1.0e-10:
        raise ValueError("Calibration mismatch")
    return {
        **{
            k: float(x[k])
            for k in ("zero", "direct", "odds", "half_size", "product", "single")
        },
        "primary": project(u) * 0.5,
        "B_only": project(v),
        "symmetric": 0.5 * project((u + v) * 0.5),
    }


def check(d):
    x = forecasts(d)
    b = forecasts(dict(d, a=d["b"], b=d["a"], c=d["e"], e=d["c"]))
    if abs(b["symmetric"] + x["symmetric"]) >= 1e-10:
        raise ValueError("Swap check failed")
    return x
