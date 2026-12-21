"""Run from checkout root after installation."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from rankdrift.api import RankingAudit

X, y = load_digits(return_X_y=True)
train, test, a, b = train_test_split(X / 16, y == 8, stratify=y, test_size=.4, random_state=17)
groups = np.arange(len(b)) // 6
audit = RankingAudit.from_estimators(
    LogisticRegression(max_iter=500).fit(train, a),
    RandomForestClassifier(n_estimators=80, random_state=17).fit(train, a),
    test, b, groups, groups, positive=True)
stats, curve = audit.run(.1, draws=500)
out = Path("docs")
out.mkdir(exist_ok=True)
(out / "index.html").write_text((out / "viewer.template").read_text(encoding="utf8").replace(
    "__ROWS__", curve.to_json(orient="records")), encoding="utf8")
print(len(b), stats["shift"])

