"""Joint ranking sensitivity across a continuous range, conditional on observed label strata."""

from continuous11 import params, allpairs
from engine import dense
import pandas as pd, numpy as np, argparse, csv, re
from itertools import combinations


def audit(t, draws=5000, seed=11103):
    if list(t)[:3] != ["group", "cluster", "label"] or t.shape[1] < 5:
        raise ValueError("Need group,cluster,label then at least two score columns")
    if not t.columns.is_unique or any(
        not re.fullmatch("[A-Za-z][A-Za-z0-9_. -]*", name) for name in t.columns[3:]
    ):
        raise ValueError("Use distinct score names beginning with a letter")
    t = t.copy()
    for col in ("group", "cluster"):
        if t[col].isna().any():
            raise ValueError("Missing identifiers")
        t[col] = t[col].astype(str).str.strip()
    if (
        not len(t)
        or t.isna().any().any()
        or not np.isfinite(t.iloc[:, 2:].to_numpy(float)).all()
    ):
        raise ValueError("Missing or nonfinite values")
    if not all(t[k].astype(str).str.strip().ne("").all() for k in ["group", "cluster"]):
        raise ValueError("Empty identifiers")
    if t.groupby("group").cluster.nunique().max() > 1:
        raise ValueError("Groups must nest in clusters")
    if set(t.label) != {0, 1}:
        raise ValueError("Expected binary labels")
    h = dense(t.group)
    g = dense(t.cluster)
    y = t.label.to_numpy(int)
    k = g.max() + 1
    pos = np.bincount(h, weights=y)[h]
    n = np.bincount(h)[h]
    w = [y * (pos < n), (1 - y) * (pos > 0), pos == 0]
    support = [len(np.unique(g[u > 0])) for u in w]
    if min(support) < 1:
        raise ValueError("Missing stratum")
    if draws < 100:
        raise ValueError("Need at least 100 draws")
    models = list(t)[3:]
    info = [params(t[j].to_numpy(float), w, g) for j in models]
    grid = np.linspace(0, 0.8, 41)
    fixed = allpairs(info, np.ones((1, k)), grid)[0]
    fine = allpairs(info, np.ones((1, k)), np.linspace(0, 0.8, 801))[0]
    rng = np.random.default_rng(seed)
    dev = []
    for j in range(0, draws, 50):
        Z = np.array(
            [
                np.bincount(v, minlength=k)
                for v in rng.integers(k, size=(min(50, draws - j), k))
            ]
        )
        good = np.logical_and.reduce([Z[:, np.unique(g[u > 0])].sum(1) > 0 for u in w])
        if not good.any():
            continue
        b = allpairs(info, Z[good], grid)
        dev.extend(
            np.maximum(b[:, :, 1] - fixed[:, 0], fixed[:, 1] - b[:, :, 0]).max((1, 2))
        )
    ok = len(dev) >= 0.95 * draws and min(support) >= 20
    m = np.quantile(dev, 0.95, method="higher") if ok else np.nan
    out = []
    for (a, b), v in zip(combinations(models, 2), fine):
        l, r = v[0].min(), v[1].max()
        result = (
            "insufficient support"
            if not ok
            else ("A" if l - m > 1e-12 else "B" if r + m < -1e-12 else "unresolved")
        )
        out.append(
            dict(
                A=a,
                B=b,
                lower=l,
                upper=r,
                margin=m,
                joint_order=result,
                valid=len(dev),
                draws=draws,
                mixed_clusters=support[0],
                control_only_clusters=support[2],
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("out")
    p.add_argument("--draws", type=int, default=5000)
    opt = p.parse_args()
    with open(opt.csv, encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Expected unique headers")
    t = pd.read_csv(
        opt.csv, dtype={"group": str, "cluster": str}, keep_default_na=False
    )
    audit(t, opt.draws).to_csv(opt.out, index=False, mode="x")
