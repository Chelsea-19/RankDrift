"""Research-only CLI for aggregate forecasts and locked comparison against observed test labels."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .engine import P, R, actual, dense, sha, strata
from .stable import check

SCRIPTS = ("engine.py", "forecast.py", "stable.py", "trial.py")


def load(path, kind):
    cols = {
        "source": ["group", "label", "score_a", "score_b"],
        "target": ["record", "group", "score_a", "score_b"],
        "labels": ["record", "label"],
    }[kind]
    t = pd.read_csv(path, dtype={"group": str, "record": str}, keep_default_na=False)
    if list(t) != cols or not len(t):
        raise ValueError(kind + " needs " + ",".join(cols))
    if "group" in t:
        t.group = t.group.str.strip()
        if t.group.eq("").any():
            raise ValueError("Missing group")
    if "record" in cols:
        t.record = t.record.str.strip()
        if not t.record.is_unique or t.record.eq("").any():
            raise ValueError("Unique record keys required")
    for k in set(cols) - {"group", "record"}:
        t[k] = pd.to_numeric(t[k], errors="raise").astype(float)
        if not np.isfinite(t[k]).all():
            raise ValueError("Nonfinite value")
    if "label" in cols and set(t.label) != {0, 1}:
        raise ValueError("Binary labels required")
    return t


def inputs(a, b):
    x = load(a, "source")
    z = load(b, "target")
    if set(x.group) & set(z.group):
        raise ValueError("Groups overlap")
    if not (z.groupby("group").size() > 1).any():
        raise ValueError("No target group has two observations")
    return x, z


def commit(a, b, receipt, prevalence=P):
    if not (0 < prevalence < 1) or not np.isfinite(prevalence):
        raise ValueError("Specify a case fraction strictly between zero and one")
    x, z = inputs(a, b)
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
        est = check(d, rate=prevalence)
    t = dict(
        source=sha(a),
        target=sha(b),
        scripts=[sha(R / k) for k in SCRIPTS],
        source_n=len(x),
        target_n=len(z),
        case_fraction=float(prevalence),
        primary="primary",
        rule="half of A-only estimate with percentile transform",
        estimates=est,
    )
    payload = json.dumps(t, indent=2, allow_nan=False)
    with Path(receipt).open("x", encoding="utf8", newline="\n") as f:
        f.write(payload)
    return sha(receipt)


def evaluate(a, b, receipt, expected, labels):
    receipt = Path(receipt)
    if sha(receipt) != expected:
        raise ValueError("Incorrect receipt digest")
    info = json.loads(receipt.read_text(encoding="utf8"))
    if info["source"] != sha(a) or info["target"] != sha(b):
        raise ValueError("Input modified")
    if info["scripts"] != [sha(R / k) for k in SCRIPTS]:
        raise ValueError("Code changed")
    x, z = inputs(a, b)
    y = load(labels, "labels")
    if set(z.record) != set(y.record):
        raise ValueError("Missing labels or wrong length")
    rate = float(info.get("case_fraction", P))
    obs = actual(
        z.group.values,
        y.set_index("record").loc[z.record, "label"].values,
        z.score_a.values,
        z.score_b.values,
        rate=rate,
    )[0]
    w = strata(dense(z.group), y.set_index("record").loc[z.record, "label"].values)
    support = [z.group.values[v > 0] for v in w[[0, 2]]]
    n1, n2 = [len(np.unique(s)) for s in support]
    return pd.DataFrame(
        [
            dict(
                mixed_groups=n1,
                control_only_groups=n2,
                method=k,
                forecast=v,
                observed=obs,
                absolute_error=abs(v - obs),
                error_minus_zero=abs(v - obs) - abs(obs),
            )
            for k, v in info["estimates"].items()
        ]
    )


def add_arguments(parser):
    for k in ["source", "target", "receipt"]:
        parser.add_argument(k, type=Path)
    parser.add_argument(
        "--prevalence",
        type=float,
        default=None,
        help="Standardized positive prevalence strictly between 0 and 1 (default: 902/24792)",
    )
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--out", type=Path)
    return parser


def run_cli(a, parser=None):
    if a.labels:
        if not a.expected or not a.out:
            msg = "Need --expected and --out"
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)
        if a.prevalence is not None:
            msg = "--prevalence is locked at commit time and cannot be set with --labels"
            if parser is not None:
                parser.error(msg)
            raise ValueError(msg)
        t = evaluate(a.source, a.target, a.receipt, a.expected, a.labels)
        t.to_csv(a.out, index=False, mode="x", lineterminator="\n")
        print(t.to_string(index=False))
    elif a.expected or a.out:
        msg = "--expected and --out require --labels"
        if parser is not None:
            parser.error(msg)
        raise ValueError(msg)
    else:
        prevalence = P if a.prevalence is None else a.prevalence
        print(commit(a.source, a.target, a.receipt, prevalence=prevalence))


def main(argv=None):
    cli = add_arguments(argparse.ArgumentParser(description=__doc__))
    run_cli(cli.parse_args(argv), parser=cli)


if __name__ == "__main__":
    main()
