import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from rankdrift.audit import (
    analysis,
    arrays,
    clean,
    compare_pilot,
    curve,
    interval_bounds,
    load_csv,
    prep,
    yield_table,
)
from rankdrift.cli import main as cli_main
from rankdrift.engine import P
from rankdrift.examples import generate
from rankdrift.joint import audit
from rankdrift.trial import commit, evaluate, inputs, load


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name) / "example"
        generate(cls.d)
        cls.data = pd.read_csv(cls.d / "joint.csv")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_independent_weighted_precision(self):
        t = clean(self.data)
        g, masks, scores = arrays(t)
        q = np.array([0, 0.03, 0.35, 0.5, 0.8])
        ref = curve(prep(g, masks, scores), np.ones(g.max() + 1), P, q)[0]
        for j, x in enumerate(q):
            w = sum(
                m * value / m.sum()
                for m, value in zip(masks, [P, (1 - P) * (1 - x), (1 - P) * x])
            )
            for i, score in enumerate(scores):
                self.assertAlmostEqual(
                    ref[i, j],
                    average_precision_score(t.label, score, sample_weight=w),
                    places=11,
                )

    def test_bounds_contain_finer_grid(self):
        g, m, s = arrays(self.data)
        info = prep(g, m, s)
        q = np.linspace(0, 0.8, 9)
        low, high = interval_bounds(info, P, q)
        a, b = curve(info, np.ones(g.max() + 1), P, np.linspace(0, 0.8, 81))[0]
        for j in range(8):
            v = (a - b)[10 * j : 10 * j + 11]
            self.assertGreaterEqual(v.min() + 1e-13, low[j])
            self.assertLessEqual(v.max() - 1e-13, high[j])

    def test_joint_invariance_and_support(self):
        x = audit(self.data, 100)
        self.assertEqual(len(x), 3)
        self.assertTrue((x.valid == 100).all())
        alt = audit(self.data, 100, prevalence=0.2)
        self.assertEqual(len(alt), 3)
        self.assertNotAlmostEqual(x.lower.iloc[0], alt.lower.iloc[0])
        small = audit(self.data.head(64), 100)
        self.assertTrue((small.joint_order == "insufficient support").all())
        with self.assertRaises(ValueError):
            audit(self.data, 99)
        with self.assertRaises(ValueError):
            audit(self.data, 100, prevalence=0.0)

    def test_group_nesting(self):
        t = self.data.copy()
        t.loc[0, "cluster"] = "different"
        with self.assertRaises(ValueError):
            audit(t, 100)
        with self.assertRaises(ValueError):
            clean(t)

    def test_tie_and_zero(self):
        t = self.data.assign(score_b=1.0, score_a=1.0)
        s, z = analysis(t, 0.1, 0)
        self.assertEqual(s["shift"], 0.0)
        np.testing.assert_allclose(z.ap_a, 0.1)
        self.assertEqual(yield_table(t).score_a.sum(), 10)

    def test_invalid_data(self):
        for x in [0, 1, -0.5, np.nan]:
            with self.assertRaises(ValueError):
                analysis(self.data, x, 0)
        with self.assertRaises(ValueError):
            clean(self.data.assign(score_a=np.inf))
        with self.assertRaises(ValueError):
            arrays(self.data.assign(group="a"))
        with self.assertRaises(ValueError):
            compare_pilot({}, self.data, self.data, 0.05)

    def test_forecast_lock(self):
        a, b, y = [self.d / f for f in ["training.csv", "target.csv", "labels.csv"]]
        with tempfile.TemporaryDirectory() as td:
            r = Path(td) / "r.json"
            key = commit(a, b, r)
            t = evaluate(a, b, r, key, y).set_index("method")
            self.assertAlmostEqual(t.loc["zero", "error_minus_zero"], 0)
            self.assertAlmostEqual(
                t.loc["primary", "forecast"] * 2, t.loc["single", "forecast"]
            )
            s = analysis(self.data, P, 0)[0]
            self.assertAlmostEqual(t.observed.iloc[0], s["shift"])
            r_alt = Path(td) / "r_alt.json"
            key_alt = commit(a, b, r_alt, prevalence=0.2)
            t_alt = evaluate(a, b, r_alt, key_alt, y).set_index("method")
            s_alt = analysis(self.data, 0.2, 0)[0]
            self.assertAlmostEqual(t_alt.observed.iloc[0], s_alt["shift"])
            with self.assertRaises(FileExistsError):
                commit(a, b, r)
            with self.assertRaises(ValueError):
                evaluate(a, b, r, "bad", y)
            other = Path(td) / "other.csv"
            other.write_bytes(b.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                evaluate(a, other, r, key, y)
            r.write_bytes(r.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                evaluate(a, b, r, key, y)

    def test_cli_forecast_subcommand(self):
        a, b = self.d / "training.csv", self.d / "target.csv"
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "forecast.json"
            cli_main(["forecast", str(a), str(b), "--prevalence", "0.2", "--out", str(out)])
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertAlmostEqual(payload["case_fraction"], 0.2)
            self.assertEqual(len(payload["estimates"]), 9)
            self.assertAlmostEqual(
                payload["estimates"]["primary"] * 2,
                payload["estimates"]["single"],
            )

    def test_blind_schema(self):
        with tempfile.TemporaryDirectory() as td:
            a = self.d / "training.csv"
            b = Path(td) / "bad.csv"
            t = pd.read_csv(self.d / "target.csv")
            t.assign(label=1).to_csv(b, index=False)
            with self.assertRaises(ValueError):
                inputs(a, b)
            t.assign(group="p000").to_csv(b, index=False)
            with self.assertRaises(ValueError):
                inputs(a, b)
            t.assign(record="same").to_csv(b, index=False)
            with self.assertRaises(ValueError):
                load(b, "target")
            b.write_text("group,cluster,label,score_a,score_a,score_b\n")
            with self.assertRaises(ValueError):
                load_csv(b)
