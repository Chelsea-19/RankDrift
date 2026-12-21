import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Portable(unittest.TestCase):
    def test_counts(self):
        output = subprocess.check_output([sys.executable, "-m", "rankdrift", "preflight",
                                          str(ROOT / "examples/input.csv")])
        stats = json.loads(output)
        self.assertEqual([stats[k] for k in ("mixed_positives", "mixed_negatives",
                                             "negative_only_controls")], [1, 1, 1])
