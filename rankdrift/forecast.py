"""Aggregate forecast. Source needs binary labels, target accepts only groups and two scores."""

import argparse
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .engine import P, dense, estimand, expected, features, forecast, logistic, orders


def predict(source, target, rate=P):
    g, y, a, b = source
    h, c, d = target
    if set(g) & set(h):
        raise ValueError("shared group")
    x = forecast(source, target, rate=rate)
    G, H = dense(g), dense(h)
    X = features(np.r_[G, H + G.max() + 1], np.r_[a, c], np.r_[b, d])
    prob = logistic(X[: len(g)], y, X[len(g) :]).clip(1e-9, 1 - 1e-9)
    u = orders(c, d)
    n = np.bincount(H)[H]
    pos = expected(H, prob)[0]

    def shift(p0):
        return estimand(
            u, np.array([pos, (1 - prob) * (1 - p0), (1 - prob) * p0]), rate=rate
        )[0]

    x["size"] = shift((1 - y.mean()) ** (n - 1))
    x["half_size"] = 0.5 * x["size"]
    x["half_product"] = x["product"] * 0.5
    j = logistic(X[: len(g), :3], y, X[len(g) :, :3])
    x["single"] = estimand(u, expected(H, j), rate=rate)[0]
    return x


def add_arguments(parser):
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument(
        "--prevalence",
        type=float,
        default=P,
        help="Standardized positive prevalence strictly between 0 and 1 (default: 902/24792)",
    )
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    return parser


def run_cli(opt):
    from .stable import check
    from .trial import inputs

    if not (0 < opt.prevalence < 1) or not np.isfinite(opt.prevalence):
        raise ValueError("Specify a case fraction strictly between zero and one")
    x, z = inputs(opt.source, opt.target)
    d = dict(
        g=dense(x.group),
        y=x.label.to_numpy(),
        a=x.score_a.to_numpy(),
        b=x.score_b.to_numpy(),
        h=dense(z.group),
        c=z.score_a.to_numpy(),
        e=z.score_b.to_numpy(),
    )
    with threadpool_limits(1):
        est = check(d, rate=opt.prevalence)
    payload = json.dumps(
        dict(case_fraction=float(opt.prevalence), estimates=est),
        indent=2,
        allow_nan=False,
    )
    if opt.out:
        with opt.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(payload + "\n")
    print(payload)


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
