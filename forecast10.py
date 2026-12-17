"""Aggregate forecast. Source needs binary labels, target accepts only groups and two scores."""

from engine import dense, features, forecast, logistic, orders, expected, estimand
import numpy as np


def predict(source, target):
    g, y, a, b = source
    h, c, d = target
    if set(g) & set(h):
        raise ValueError("shared group")
    x = forecast(source, target)
    G, H = dense(g), dense(h)
    X = features(np.r_[G, H + G.max() + 1], np.r_[a, c], np.r_[b, d])
    prob = logistic(X[: len(g)], y, X[len(g) :]).clip(1e-9, 1 - 1e-9)
    u = orders(c, d)
    n = np.bincount(H)[H]
    pos = expected(H, prob)[0]

    def shift(p0):
        return estimand(u, np.array([pos, (1 - prob) * (1 - p0), (1 - prob) * p0]))[0]

    x["size"] = shift((1 - y.mean()) ** (n - 1))
    x["half_size"] = 0.5 * x["size"]
    x["half_product"] = x["product"] * 0.5
    j = logistic(X[: len(g), :3], y, X[len(g) :, :3])
    x["single"] = estimand(u, expected(H, j))[0]
    return x
