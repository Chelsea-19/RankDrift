"""Pandas and fitted classifier entry points."""
import numpy as np
import pandas as pd
from .audit import clean, analysis


class RankingAudit:
    def __init__(self, frame):
        self.frame = clean(frame)

    @classmethod
    def from_estimators(cls, a, b, X, y, groups, clusters, *, positive=1):
        """Supply aligned held-out rows in positional order."""
        for v in (y, groups, clusters):
            if isinstance(v, pd.Series) and hasattr(X, "index") and not v.index.equals(X.index):
                raise ValueError("Unaligned index")
        y = np.asarray(y)
        if y.ndim != 1 or pd.isna(y).any() or len(y) != len(X):
            raise ValueError("Invalid labels")

        def score(model):
            classes = list(model.classes_)
            if len(classes) != 2 or set(classes) != set(y) or positive not in classes:
                raise ValueError("Expected matching binary classes")
            probs = np.asarray(model.predict_proba(X))
            if probs.shape != (len(y), 2) or not np.all((0 <= probs) & (probs <= 1)) or not np.allclose(probs.sum(1), 1):
                raise ValueError("Invalid probabilities")
            return probs[:, classes.index(positive)]

        return cls(pd.DataFrame(dict(group=np.asarray(groups), cluster=np.asarray(clusters),
                                     label=(y == positive).astype(int), score_a=score(a), score_b=score(b))))

    def run(self, prevalence, *, draws=2000, seed=9013):
        if not 0 < prevalence < 1:
            raise ValueError("Expected prevalence in (0,1)")
        return analysis(self.frame, prevalence, draws=draws, seed=seed)

    @staticmethod
    def plot(curve, ax=None):
        return curve.plot(x="q", y=["ap_a", "ap_b"], ax=ax,
                          xlabel="Negative-only share of controls", ylabel="Average precision")

