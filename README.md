# RankDrift

[Interactive Digits](https://chelsea-19.github.io/RankDrift/) · [Interactive Digits audit and estimator API](docs/API.md) · [Install v1.2.0](https://github.com/Chelsea-19/RankDrift/releases/download/v1.2.0/rankdrift-1.2.0-py3-none-any.whl)

[![Windows and Linux checks](https://github.com/Chelsea-19/RankDrift/actions/workflows/reproduce.yml/badge.svg?branch=main)](https://github.com/Chelsea-19/RankDrift/actions/workflows/reproduce.yml) · **Python 3.11+** · **CPU** · **MIT License** · **Offline after installation**

**Would the same model still win if you changed where the negative examples came from?** RankDrift is the standalone statistical auditing tool accompanying *Certifying splicing predictor rankings across score definitions and control mixtures*. Given a CSV of predictor scores, it evaluates how average precision (AP) gaps behave across control mixtures, certifies pairwise rankings jointly across multiple predictors, and locks unlabeled drift forecasts before target labels arrive.

This repository provides the standalone statistical package and a self-contained synthetic demonstration. Empirical benchmark cohorts analyzed in the paper (MFASS, COMPASS, and ClinVar, including the processed human benchmark at Zenodo [10.5281/zenodo.18413912](https://doi.org/10.5281/zenodo.18413912)) are obtained from their original public sources rather than redistributed here.

[Run the demo](#run-the-demo) · [Prepare a CSV](#prepare-a-csv) · [Compare models](#compare-models) · [Lock a forecast](#lock-a-forecast) · [External datasets](#external-datasets) · [Statistical details](METHODS.md)

![On the synthetic fixture A starts ahead at zero, but B leads when half of negatives come from all-negative groups.](docs/demo.svg)

### Read the reversal

The demo holds the positive examples and their prevalence fixed. At the left edge, all negatives come from groups containing both classes. Moving right increases the share drawn from groups with no observed positives. The scores stay fixed throughout.

| Share from all-negative groups | AP of A | AP of B | A − B | Leader |
|---:|---:|---:|---:|:---|
| 0% | 0.1960 | 0.1355 | +0.0605 | A |
| 50% | 0.1169 | 0.1619 | −0.0450 | B |

The gap changes by **−0.1055 AP units**. A reversal occurs because the gap crosses zero. A large change alone would not establish a reversal. In this generated example the joint comparison returns `unresolved`, so the sample does not support declaring a stable winner across the entire interval.

## Offline quick check

[Run in Google Colab](https://colab.research.google.com/github/Chelsea-19/RankDrift/blob/main/examples/quickstart.ipynb) · [Report a reproduction](https://github.com/Chelsea-19/RankDrift/issues/new?template=reproduction.md)

Check paired CSV inputs and report stratum counts before bootstrapping. Run from the repository root with Python 3.11.

```sh
python -m pip install .
rankdrift preflight examples/input.csv
```

Expect one mixed positive, one mixed negative and one negative-only control. This fixture tests format only. Run rankdrift demo --out new-demo for the full synthetic audit.

[Input example](examples/input.csv) · [Releases](https://github.com/Chelsea-19/RankDrift/releases) · [Contribute](CONTRIBUTING.md)

## Run the demo

Start in a terminal with 64-bit Python 3.11 or newer.

```sh
git clone https://github.com/Chelsea-19/RankDrift.git
cd RankDrift
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux or macOS**

```sh
python3.11 -m venv .venv
. .venv/bin/activate
```

**Install and run** in the activated environment.

```sh
python -B verify.py
python -m pip install --only-binary=:all: --require-hashes -r requirements.txt
python -m pip check
python -B -m rankdrift demo --out out
```

You can also install the `rankdrift` console entry point locally (`python -m pip install --no-deps --no-build-isolation -e .`) and invoke `rankdrift <subcommand>` directly.

Open **`out/audit/report.html`** in your browser. The demo generates 320 synthetic target records in 80 groups and 40 clusters, then runs all three workflows. No study files, GPU, API key or model download are needed. Each run needs a fresh destination.

| What to inspect | Where to look |
|---|---|
| How the AP gap changes relative to the starting mix | `out/audit/report.html` |
| The values behind the chart above | `out/audit/curve.csv` |
| Which model leads on each of 800 narrow intervals for this sample | `out/audit/order.csv` |
| Which pairwise rankings survive the joint uncertainty margin | `out/order.csv` |
| How nine forecasts compare with predicting zero change | `out/errors.csv` |
| Input and code digests, predictions and demo checks | `out/receipt.json` and `out/verification.json` |

## Prepare a CSV

Use UTF-8, a header, binary labels and finite numeric scores. Higher scores should favor positives. A `group` defines where negatives come from. A `cluster` defines which observations must be resampled together. Each group must belong to one cluster.

```csv
group,cluster,label,score_a,score_b,score_c
g1,c1,1,0.90,0.70,0.85
g1,c1,0,0.35,0.40,0.50
g2,c2,0,0.91,0.30,0.60
g2,c2,0,0.83,0.20,0.55
```

This tiny example illustrates the schema. Use `out/joint.csv` for the working example. You need both mixed groups and all-negative groups. The standardized curve excludes positives from all-positive groups. The native AP in the report uses the original sample, so the two AP values can differ.

## Compare models

All commands default to the MFASS reference prevalence (`902/24792 ≈ 0.0363827`), and accept `--prevalence <value>` (strictly between 0 and 1) to match any target cohort.

### Two scores with known labels

```sh
python -B -m rankdrift audit out/joint.csv --prevalence 0.03638270409809616 --draws 2000 --fine --out paired-report
```

This reads `score_a` and `score_b`. The HTML chart shows the **change in the gap**. The README chart shows **each AP separately**. The shaded band covers a 41-point grid. The `--fine` bounds describe the observed sample between grid points.

### Several scores with known labels

```sh
python -B -m rankdrift joint out/joint.csv joint-results.csv --draws 5000 --prevalence 0.03638270409809616
```

Place `group,cluster,label` first, followed by at least two named score columns. For every pair, the output identifies A and B by column name. Read `joint_order` before interpreting the point estimates.

| Result | Interpretation |
|---|---|
| `A` or `B` | That score remains ahead over the full 0–80% range after the joint margin. |
| `unresolved` | A single ordering cannot be established across the range. This includes possible crossings and imprecise estimates. |
| `insufficient support` | Fewer than 95% of draws were usable or a required group type occurs in fewer than 20 clusters. More draws cannot create missing clusters. |

## Lock a forecast

Use this workflow when the training set is labeled and the target scores are known. Keep target labels separate until after the receipt is saved. The following files are generated by the demo.

| File | Exact column order |
|---|---|
| Training | `group,label,score_a,score_b` |
| Unlabeled target | `record,group,score_a,score_b` |
| Labels released later | `record,label` |

To inspect the nine forecasts directly without writing a receipt:

```sh
python -B -m rankdrift forecast out/training.csv out/target.csv --prevalence 0.03638270409809616
```

**Before labels arrive**, make sure training and target groups do not overlap. Run the following command and store its printed SHA-256 digest independently of the receipt.

```sh
python -B -m rankdrift trial out/training.csv out/target.csv receipt.json --prevalence 0.03638270409809616
```

**After labels arrive**, replace `SAVED_SHA256` with the original digest. Each target record needs exactly one matching label. Row order can differ. Evaluation automatically uses the `case_fraction` locked in `receipt.json`.

```sh
python -B -m rankdrift trial out/training.csv out/target.csv receipt.json --labels out/labels.csv --expected SAVED_SHA256 --out comparison.csv
```

A negative `error_minus_zero` means the method had smaller absolute error than predicting zero change on this target. The digest detects changes to the receipt. The evaluation also checks the recorded inputs and scripts. Independent custody and timestamps are still needed for a prospective blind study. The synthetic demo cannot establish forecasting performance on new studies.

## External datasets

To audit an external benchmark (for example, the processed human splicing benchmark at Zenodo [10.5281/zenodo.18413912](https://doi.org/10.5281/zenodo.18413912) or your own scored cohort), export a CSV outside this repository with columns `group,cluster,label,<score_1>,<score_2>[,...]`:

- `group`: assay unit defining mixed vs. control-only negative pools (for example, exon or minigene ID).
- `cluster`: independent resampling unit containing one or more groups (for example, connected component or gene ID); each `group` must nest inside a single `cluster`.
- `label`: binary outcome (`1` = positive/disruptive, `0` = negative/neutral).
- `<score_i>`: finite numeric predictor scores oriented so higher values favor `label == 1`.

Then run `rankdrift audit` (with `score_a,score_b`) or `rankdrift joint` (for two or more predictors), passing `--prevalence` set to the positive fraction of your reference cohort.

## Verification and reuse

```sh
python -B -m unittest discover -s tests -v
```

The tests compare weighted AP with scikit-learn, check ties and continuous bounds, verify configurable prevalence, and challenge the receipt with altered files. If verification fails, use a clean checkout with LF line endings. Keep real data and reports outside the repository.

See [Methods and data](METHODS.md) for the formulas, resampling assumptions and limits. Cite the [software metadata](CITATION.cff) together with the version and commit you used. Released under the [MIT License](LICENSE).
