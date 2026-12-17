# Rank Shift Audit

How stable is the ordering of two or more scoring systems when the source of negative examples changes? Rank Shift Audit evaluates **existing scores** and reports aggregate changes in average precision (AP). It runs offline on CPU.

| Task | Command | Main output |
|---|---|---|
| Audit two scores after labels are available | `rankaudit.py` | An HTML report, a curve and optional bounds on 800 subintervals |
| Compare several score columns together | `joint11.py` | Pairwise bounds, bootstrap margin and unresolved comparisons |
| Record a forecast before seeing target labels | `trial11.py` | A receipt digest and, after labels arrive, an error table against the zero-change baseline |

The demo generates artificial data locally. No scores, sequences, model weights or empirical paper inputs are bundled. A successful demo establishes software behavior only. Forecast accuracy on independent studies and real-world utility remain separate questions.

## Quick start

Use a fresh 64-bit CPython 3.11 environment. The installer needs PyPI or a local wheelhouse. Calculation is offline. Run from the project root.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `. .venv/bin/activate` in a POSIX shell.

```sh
python -B verify.py
python -m pip install --only-binary=:all: --require-hashes -r requirements.txt
python -m pip check
python -B -m unittest discover -s tests -v
python -B demo.py --out out
```

Choose a new output directory each time. `verify.py` checks the distributed files against their SHA-256 manifest. Use a clean copy with LF line endings.


## Run individual commands

The demo generates the example CSVs in `out/`. The following commands use a new destination for each result. Use the Python interpreter from the environment above.

```sh
python -B rankaudit.py out/joint.csv --prevalence 0.03638270409809616 --draws 2000 --fine --out paired-report
python -B joint11.py out/joint.csv order.csv --draws 5000
python -B trial11.py out/training.csv out/target.csv receipt.json
```

Retain the digest printed by the last command independently before viewing target labels. After labels are released, replace `SAVED_SHA256` with that original digest.

```sh
python -B trial11.py out/training.csv out/target.csv receipt.json --labels out/labels.csv --expected SAVED_SHA256 --out comparison.csv
```

Open `out/audit/report.html` in a browser for the synthetic two-score report. `out/order.csv` covers all model pairs. `out/errors.csv` compares nine forecasting rules. The synthetic demo intentionally has all labels available locally and cannot demonstrate prospective validation.

## Scope and citation

See [Methods and data](METHODS.md) for the input contract, calculations and limits. Cite the software version and commit used in your analysis. The [citation file](CITATION.cff) identifies the software only.

This local candidate carries no public licence. Synthetic examples are generated from code. No external data is bundled.
