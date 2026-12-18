"""Run the three command-line workflows on artificial observations."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from .engine import P
from .examples import generate

ROOT = Path(__file__).resolve().parent.parent


def _subenv():
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    root = str(ROOT)
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if root not in parts:
        parts.insert(0, root)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def add_arguments(parser):
    parser.add_argument("--out", type=Path, default=Path("out"))
    return parser


def run_cli(opt, parser=None):
    out = opt.out.resolve()
    if out.exists():
        msg = "Select a new output directory."
        if parser is not None:
            parser.error(msg)
        raise FileExistsError(msg)
    if (ROOT / "verify.py").is_file() and (ROOT / "manifest.json").is_file():
        subprocess.check_call([sys.executable, "-B", str(ROOT / "verify.py")])
    out.parent.mkdir(exist_ok=True, parents=True)
    env = _subenv()
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        work = Path(folder) / "report"
        generate(work)

        def cli(subcmd, *args):
            return subprocess.check_output(
                [sys.executable, "-B", "-m", "rankdrift", subcmd, *args],
                cwd=work,
                env=env,
                text=True,
            ).strip()

        trial = ["training.csv", "target.csv", "receipt.json"]
        digest = cli("trial", *trial)
        cli(
            "trial",
            *trial,
            "--labels",
            "labels.csv",
            "--expected",
            digest,
            "--out",
            "errors.csv",
        )
        cli("joint", "joint.csv", "order.csv", "--draws", "500")
        cli(
            "audit",
            "joint.csv",
            "--out",
            "audit",
            "--prevalence",
            str(P),
            "--draws",
            "500",
            "--fine",
        )
        errors = pd.read_csv(work / "errors.csv").set_index("method")
        order = pd.read_csv(work / "order.csv")
        summary = json.loads((work / "audit/summary.json").read_text(encoding="utf-8"))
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
            json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        work.rename(out)
    print("PASS", info)


def main(argv=None):
    parser = add_arguments(argparse.ArgumentParser(description=__doc__))
    run_cli(parser.parse_args(argv), parser=parser)


if __name__ == "__main__":
    main()
