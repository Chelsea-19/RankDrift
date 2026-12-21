# Interactive Digits audit and estimator API

Python 3.11 or 3.12. Install the release and check the CLI.

```sh
python -m pip install https://github.com/Chelsea-19/RankDrift/releases/download/v1.2.0/rankdrift-1.2.0-py3-none-any.whl
rankdrift preflight --help
```

### Paired model audit

```python
from rankdrift.api import RankingAudit
audit = RankingAudit(frame)  # group, cluster, label, score_a, score_b
# Or use fitted binary classifiers with aligned held-out rows:
audit = RankingAudit.from_estimators(a, b, X_test, y_test, groups, clusters, positive=1)
stats, curve = audit.run(.10, draws=2000)
audit.plot(curve)  # install matplotlib for plotting
```

Supply both mixed and negative-only groups. Each group belongs to one cluster. Scores increase toward the positive class. The analysis holds prevalence fixed while varying the fraction of controls from negative-only groups.

### [Explore the Digits example](https://chelsea-19.github.io/RankDrift/)

Run `python examples/digits.py` from the installed checkout and open docs/index.html locally. The script fits logistic regression and a random forest to scikit-learn Digits (8 vs rest), then evaluates 719 held-out rows. Consecutive groups of six, including a final partial group, are artificial. At q=0.5 the A−B AP gap moved by −0.0189 relative to q=0 (500 bootstrap draws for the band). The slider shows changes and their simultaneous 95% band. This example does not establish domain generalization or a ranking reversal.
