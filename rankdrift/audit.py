"""Audit paired binary rankings under changes in the negative pool. Offline CPU CLI."""

import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .engine import P

COLS = ["group", "cluster", "label", "score_a", "score_b"]
Q = np.linspace(0, 0.8, 41)


def clean(t):
    if not set(COLS) <= set(t):
        raise ValueError("Missing columns: " + str(sorted(set(COLS) - set(t))))
    t = t[COLS].copy().reset_index(drop=True)
    if t.isna().any().any() or not len(t):
        raise ValueError("Empty data or missing values")
    for c in COLS[2:]:
        t[c] = pd.to_numeric(t[c], errors="raise")
    if not np.isfinite(t[COLS[2:]].to_numpy(float)).all():
        raise ValueError("Non-finite value")
    if set(t.label) != {0, 1}:
        raise ValueError("Both binary labels required")
    if t.groupby("group").cluster.nunique().max() > 1:
        raise ValueError("Each group must be inside one cluster")
    return t


def arrays(t):
    t = clean(t)
    g = pd.factorize(t.cluster)[0]
    h = t.groupby("group").label
    n = h.transform("size").to_numpy()
    p = h.transform("sum").to_numpy()
    y = t.label.to_numpy()
    strata = [(y == 1) & (p < n), (y == 0) & (p > 0), p == 0]
    if not all(a.any() for a in strata):
        raise ValueError("Requires mixed groups and groups without positives")
    return g, strata, [t[c].to_numpy(dtype=float) for c in COLS[3:]]


def prep(g, masks, scores):
    # One bin per distinct case score. A control in bin i contributes from threshold i on.
    out = []
    for s in scores:
        levels = np.unique(-s[masks[0]])
        bins = np.searchsorted(levels, -s)
        out.append((len(levels), [(bins[m], g[m]) for m in masks]))
    return out


def curve(info, w, p, q):
    ap = []
    slopes = []
    for L, parts in info:

        def cdf(b, g):
            v = w[g]
            if v.sum() == 0:
                raise ValueError("Empty resampling stratum")
            return np.cumsum(np.bincount(b, weights=v, minlength=L + 1)[:L]) / v.sum()

        r, u, v = [cdf(*z) for z in parts]
        dr = np.diff(r, prepend=0)
        a = r + (1 / p - 1) * u
        b = (1 / p - 1) * (v - u)
        slopes.append(float(-(dr * r * b / np.maximum(a, 1e-30) ** 2).sum()))
        ap.append(
            ((dr * r)[:, None] / np.maximum(a[:, None] + b[:, None] * q, 1e-30)).sum(0)
        )
    return np.stack(ap), slopes[0] - slopes[1]


def interval_bounds(info, p, q=Q):
    # Per-threshold precision is monotone in q, even if the sum is not.
    limits = []
    for L, parts in info:

        def tail(ix, g):
            return np.bincount(ix, minlength=L + 1)[:L].cumsum() / len(ix)

        r, a, b = [tail(*z) for z in parts]
        c = (np.diff(r, prepend=0) * r)[:, None] / (
            r[:, None] + (1 / p - 1) * ((1 - q) * a[:, None] + q * b[:, None])
        )
        limits.append(
            [
                np.minimum(c[:, :-1], c[:, 1:]).sum(0),
                np.maximum(c[:, :-1], c[:, 1:]).sum(0),
            ]
        )
    lo = limits[0][0] - limits[1][1]
    hi = limits[0][1] - limits[1][0]
    return lo, hi


def yield_table(t):
    b = t[t.groupby("group").label.transform("size") >= 2]
    r = {}
    for k in COLS[3:]:
        top = b[b[k] == b.groupby("group")[k].transform("max")]
        r[k] = top.groupby("group").label.mean()
    f = pd.DataFrame(r)
    f["cluster"] = b.groupby("group").cluster.first()
    return f


def analysis(t, p, draws=2000, seed=9013):
    t = clean(t)
    if not (0 < p < 1) or not np.isfinite(p):
        raise ValueError("Specify a case fraction strictly between zero and one")
    if draws < 0:
        raise ValueError("Negative number of draws")
    g, masks, s = arrays(t)
    info = prep(g, masks, s)
    n = int(g.max() + 1)
    w = np.ones(n)
    ap, derivative = curve(info, w, p, Q)
    d = ap[0] - ap[1]
    shift = d - d[0]
    sizes = [int(m.sum()) for m in masks]
    f = yield_table(t)
    value = f.score_a - f.score_b
    counts = f.groupby("cluster").size()
    unique = pd.Index(pd.unique(t.cluster))
    den = counts.reindex(unique, fill_value=0).to_numpy()
    num = value.groupby(f.cluster).sum().reindex(unique, fill_value=0).to_numpy()
    stats = dict(
        records=len(t),
        clusters=n,
        groups=t.group.nunique(),
        case_fraction=float(p),
        retained_cases=sizes[0],
        mixed_controls=sizes[1],
        other_controls=sizes[2],
        omitted_cases=int(t.label.sum()) - sizes[0],
        native_ap_a=average_precision_score(t.label, s[0]),
        native_ap_b=average_precision_score(t.label, s[1]),
        D0=float(d[0]),
        D50=float(d[25]),
        shift=float(shift[25]),
        linear=float(derivative * 0.5),
        flip=bool(d[0] * d[25] < 0),
        eligible_groups=len(f),
        hits_a=f.score_a.sum(),
        hits_b=f.score_b.sum(),
        gain100=100 * value.mean(),
        wins_a=int((value > 0).sum()),
        wins_b=int((value < 0).sum()),
        draws=draws,
        seed=seed,
    )
    z = pd.DataFrame(
        {"q": Q, "ap_a": ap[0], "ap_b": ap[1], "difference": d, "change": shift}
    )
    lo, hi = interval_bounds(info, p)
    z["next_interval_min_bound"] = np.r_[lo, np.nan]
    z["next_interval_max_bound"] = np.r_[hi, np.nan]
    stats["fixed_sample_order"] = (
        "A above B"
        if lo.min() > 1e-12
        else "B above A"
        if hi.max() < -1e-12
        else "crossing observed"
        if d.min() < -1e-12 and d.max() > 1e-12
        else "undetermined"
    )
    stats["min_bound"] = float(lo.min())
    stats["max_bound"] = float(hi.max())
    if draws:
        rng = np.random.default_rng(seed)
        boot = []
        gains = []
        for _ in range(draws):
            w = np.bincount(rng.integers(n, size=n), minlength=n)
            if w @ den:
                gains.append(100 * (w @ num) / (w @ den))
            try:
                v, _ = curve(info, w, p, Q)
            except ValueError:
                continue
            b = v[0] - v[1]
            boot.append(b - b[0])
        stats.update(valid=len(boot), yield_valid=len(gains))
        if len(boot) < max(100, 0.95 * draws):
            stats["warning"] = "Insufficient valid draws. Intervals withheld."
        else:
            b = np.array(boot)
            width = np.quantile(np.max(abs(b - shift), axis=1), 0.95)
            stats.update(
                low=np.quantile(b[:, 25], 0.025),
                high=np.quantile(b[:, 25], 0.975),
                band_width=width,
            )
            z["band_low"] = shift - width
            z["band_high"] = shift + width
            z.loc[0, ["band_low", "band_high"]] = 0
        if len(gains) >= max(100, 0.95 * draws):
            stats["gain_low"], stats["gain_high"] = np.quantile(gains, [0.025, 0.975])
        if len(set(gains)) < 2:
            stats["yield_warning"] = (
                "Constant resampled gain cannot establish equivalence."
            )
    return stats, z


def write_report(out, stats, z):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf8", newline="\n"
    )
    z.to_csv(out / "curve.csv", index=False, lineterminator="\n")
    cols = ["change"] + (["band_low", "band_high"] if "band_low" in z else [])
    limit = max(0.0001, abs(z[cols]).max().max()) * 1.1

    def pts(col):
        return [
            f"{55 + 740 * q / 0.8:.2f},{140 - 110 * v / limit:.2f}"
            for q, v in zip(z.q, z[col])
        ]

    svg = '<svg viewBox="0 0 840 315" role="img" aria-label="Change in average precision difference">'
    if len(cols) == 3:
        svg += (
            '<polygon fill="#daeae9" points="'
            + " ".join(pts(cols[1]) + pts(cols[2])[::-1])
            + '"/>'
        )
    svg += (
        '<path d="M55 30V250 M55 140H795" stroke="#728290" fill="none"/><polyline fill="none" stroke="#006e68" stroke-width="3" points="'
        + " ".join(pts("change"))
        + '"/>'
    )
    for x, y, label in [
        (1, 34, f"{limit:.3f}"),
        (25, 145, "0"),
        (1, 254, f"{-limit:.3f}"),
        (215, 305, "Fraction of controls from groups without observed cases"),
    ] + [(55 + i * 185, 276, str(i / 5)) for i in range(5)]:
        svg += f'<text x="{x}" y="{y}" font-size="14">{label}</text>'
    body = '<meta charset="utf-8"><title>Paired ranking audit</title><style>body{font:16px/1.5 system-ui;max-width:850px;margin:4% auto;color:#1e3045;padding:18px}td,th{padding:4px 12px;border-bottom:1px solid #ccc;text-align:left}table{border-collapse:collapse}h2{color:#006e68}</style>'
    body += "<h1>Paired ranking audit</h1><p>Higher scores favour cases. Differences subtract B from A. Cases in mixed groups stay fixed at the stated case fraction.</p>"
    body += (
        f"<h2>Change in the AP gap at a 50% mixture is {stats['shift']:+.4f}</h2>"
        + svg
        + "</svg>"
    )
    if len(cols) == 3:
        body += "<p>Shading shows a simultaneous 95% bootstrap band on the 41-point grid. Zero change at the origin holds by definition.</p>"
    body += (
        "<h2>Order for all mixtures from 0 to 80%</h2><p>"
        + stats["fixed_sample_order"]
        + ". Bounds apply to the observed records. Sampling uncertainty is reported separately. See curve.csv for each interval.</p>"
    )
    if "forecast" in stats:
        body += f"<h2>Pilot forecast and zero baseline</h2><p>Pilot shift {stats['forecast']:+.5f}. Absolute error {stats['absolute_error']:.5f} versus {stats['zero_error']:.5f} for zero change. A correct shift direction does not imply the same winner.</p>"
    body += "<p>Yield gives one slot to every group with at least two records and shares credit for top ties. A zero-width interval does not establish equivalence. Historical yields do not measure adoption.</p>"
    body += (
        "<table>"
        + "".join(
            "<tr><th>"
            + html.escape(k)
            + "</th><td>"
            + html.escape(f"{v:.6g}" if isinstance(v, float) else str(v))
            + "</td></tr>"
            for k, v in stats.items()
        )
        + "</table>"
    )
    (out / "report.html").write_text(body, encoding="utf8", newline="\n")


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        header = next(csv.reader(file), [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Expected unique headers")
    t = pd.read_csv(
        path, dtype={"group": str, "cluster": str, "record": str}, keep_default_na=False
    )
    for k in ["group", "cluster"]:
        if k not in t:
            raise ValueError("Missing column " + k)
        t[k] = t[k].str.strip()
        if t[k].eq("").any():
            raise ValueError("Missing group or cluster")
    if "record" in t and (
        not t.record.astype(str).str.strip().is_unique
        or t.record.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Missing or duplicate record")
    return clean(t)


def compare_pilot(stats, t, pilot, p):
    for k in ["group", "cluster"]:
        if set(t[k]) & set(pilot[k]):
            raise ValueError("Shared pilot and validation " + k)
    u = analysis(pilot, p, 0)[0]
    stats.update(
        forecast=u["shift"],
        absolute_error=abs(u["shift"] - stats["shift"]),
        zero_error=abs(stats["shift"]),
        same_direction=u["shift"] * stats["shift"] > 0,
        pilot_flip=u["flip"],
        same_leader_at_zero=u["D0"] * stats["D0"] > 0,
        same_leader_at_half=u["D50"] * stats["D50"] > 0,
    )


def fine_order(t, p):
    info = prep(*arrays(t))
    q = np.linspace(0, 0.8, 801)
    out = []
    for i in range(0, 800, 10):
        grid = q[i : i + 11]
        lo, hi = interval_bounds(info, p, grid)
        out.extend(
            zip(
                grid[:-1],
                grid[1:],
                lo,
                hi,
                np.where(lo > 1e-12, "A", np.where(hi < -1e-12, "B", "undetermined")),
            )
        )
    return pd.DataFrame(
        out, columns=["left", "right", "lower_bound", "upper_bound", "leader"]
    )


def add_arguments(parser):
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--prevalence",
        type=float,
        default=P,
        help="Standardized positive prevalence strictly between 0 and 1 (default: 902/24792)",
    )
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=9013)
    parser.add_argument(
        "--pilot",
        type=Path,
        help="Optional labelled pilot with disjoint group and cluster IDs",
    )
    parser.add_argument(
        "--fine",
        action="store_true",
        help="Additionally bound the order on 800 intervals of width 0.001",
    )
    return parser


def run_cli(x):
    t = load_csv(x.csv)
    stats, z = analysis(t, x.prevalence, x.draws, x.seed)
    if x.pilot:
        compare_pilot(stats, t, load_csv(x.pilot), x.prevalence)
        stats["pilot_sha256"] = hashlib.sha256(x.pilot.read_bytes()).hexdigest()
    stats["input_sha256"] = hashlib.sha256(x.csv.read_bytes()).hexdigest()
    write_report(x.out, stats, z)
    if x.fine:
        fine_order(t, x.prevalence).to_csv(
            Path(x.out) / "order.csv", index=False, lineterminator="\n"
        )
    print(Path(x.out) / "report.html")


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    main()
