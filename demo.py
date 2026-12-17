"""Run the three command-line workflows on artificial observations."""

import argparse, json, subprocess, sys, tempfile
from pathlib import Path
from examples import generate
from verify import verify
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("out"))
    opt = p.parse_args()
    out = opt.out.resolve()
    if out.exists():
        p.error("Select a new output directory.")
    verify()
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        work = Path(folder) / "report"
        generate(work)

        def cli(name, *args):
            return subprocess.check_output(
                [sys.executable, "-B", str(ROOT / (name + ".py")), *args],
                cwd=work,
                text=True,
            ).strip()

        trial = ["training.csv", "target.csv", "receipt.json"]
        digest = cli("trial11", *trial)
        cli(
            "trial11",
            *trial,
            "--labels",
            "labels.csv",
            "--expected",
            digest,
            "--out",
            "errors.csv",
        )
        cli("joint11", "joint.csv", "order.csv", "--draws", "500")
        cli(
            "rankaudit",
            "joint.csv",
            "--out",
            "audit",
            "--prevalence",
            str(902 / 24792),
            "--draws",
            "500",
            "--fine",
        )
        errors = pd.read_csv(work / "errors.csv").set_index("method")
        order = pd.read_csv(work / "order.csv")
        summary = json.loads((work / "audit/summary.json").read_text())
        np.testing.assert_allclose(
            errors.observed, summary["shift"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            errors.loc["zero", "error_minus_zero"], 0, atol=1e-12
        )
        if (
            len(errors) != 9
            or len(order) != 3
            or len(pd.read_csv(work / "audit/order.csv")) != 800
        ):
            raise ValueError("Demo coverage")
        if not (work / "audit/report.html").is_file():
            raise ValueError("Missing report")
        info = dict(
            synthetic=True,
            pairs=len(order),
            forecasts=len(errors),
            observed_shift=summary["shift"],
            receipt=digest,
            records=summary["records"],
        )
        (work / "verification.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8"
        )
        work.rename(out)
    print("PASS", info)


if __name__ == "__main__":
    main()
