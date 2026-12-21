import unittest
from rankdrift.api import RankingAudit
import numpy as np

class TestAudit(unittest.TestCase):
    def test_classes(self):
        class Model:
            classes_ = ["yes","no"]
            def predict_proba(self,x):
                return np.array([[.9,.1],[.3,.7],[.4,.6]])
        args = (Model(),Model(),np.zeros((3,1)),["yes","no","no"],[1,1,2],[1,1,2])
        audit = RankingAudit.from_estimators(*args, positive="yes")
        self.assertEqual(audit.frame.score_a.iloc[0],.9)
        with self.assertRaises(ValueError):
            RankingAudit.from_estimators(*args)

