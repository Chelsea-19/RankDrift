"""Research-only CLI for aggregate forecasts and locked comparison against observed test labels."""

from stable11 import check
from engine import sha, dense, actual, strata, R, P
from threadpoolctl import threadpool_limits
from pathlib import Path
import numpy as np, json
import argparse, pandas as pd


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


def commit(a, b, receipt):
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
        est = check(d)
    t = dict(
        source=sha(a),
        target=sha(b),
        scripts=[
            sha(R / k)
            for k in ["engine.py", "forecast10.py", "stable11.py", "trial11.py"]
        ],
        source_n=len(x),
        target_n=len(z),
        case_fraction=P,
        primary="primary",
        rule="half of A-only estimate with percentile transform",
        estimates=est,
    )
    payload = json.dumps(t, indent=2, allow_nan=False)
    with receipt.open("x", encoding="utf8", newline="\n") as f:
        f.write(payload)
    return sha(receipt)


def evaluate(a, b, receipt, expected, labels):
    if sha(receipt) != expected:
        raise ValueError("Incorrect receipt digest")
    info = json.loads(receipt.read_text(encoding="utf8"))
    if info["source"] != sha(a) or info["target"] != sha(b):
        raise ValueError("Input modified")
    if info["scripts"] != [
        sha(R / k) for k in ["engine.py", "forecast10.py", "stable11.py", "trial11.py"]
    ]:
        raise ValueError("Code changed")
    x, z = inputs(a, b)
    y = load(labels, "labels")
    if set(z.record) != set(y.record):
        raise ValueError("Missing labels or wrong length")
    obs = actual(
        z.group.values,
        y.set_index("record").loc[z.record, "label"].values,
        z.score_a.values,
        z.score_b.values,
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


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "target", "receipt"]:
        cli.add_argument(k, type=Path)
    cli.add_argument("--labels", type=Path)
    cli.add_argument("--expected")
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if a.labels:
        if not a.expected or not a.out:
            cli.error("Need --expected and --out")
        t = evaluate(a.source, a.target, a.receipt, a.expected, a.labels)
        t.to_csv(a.out, index=False, mode="x")
        print(t.to_string(index=False))
    elif a.expected or a.out:
        cli.error("--expected and --out require --labels")
    else:
        print(commit(a.source, a.target, a.receipt))
