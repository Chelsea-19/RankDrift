# Methods and data

## Input contracts

Use UTF-8 CSV with a header and finite numeric scores. Higher scores favor positives. Group and record keys are strings. Every group must belong to one resampling cluster. A group with at least one positive and one negative is mixed. A second group type contains only negatives. Both types must be present for the observed calculation. Positives in all-positive groups are excluded from the standardized AP curve.

| Command | Required columns |
|---|---|
| `rankdrift audit` | `group,cluster,label,score_a,score_b`. Optional `record` values must be unique. |
| `rankdrift joint` | First `group,cluster,label`, followed by two or more score columns with distinct names starting with a letter. |
| `rankdrift forecast` / `trial` training | Exactly `group,label,score_a,score_b` |
| `rankdrift forecast` / `trial` target | Exactly `record,group,score_a,score_b` with unique record IDs and no labels |
| `rankdrift trial` labels | Exactly `record,label` with a one-to-one match to target records. Row order may differ. |

Labels are binary. Training and target groups use the same ID convention and must be disjoint. The optional pilot for the two-score audit must also have disjoint clusters. Keep nonpublic inputs and all real-data reports outside the project.

## Estimand

At a positive score threshold let R be the positive recall in mixed groups. Let U and V be the fractions of negative records above or tied at that threshold in mixed and all-negative groups, respectively. Set the positive fraction to p and let q be the share of negatives drawn from all-negative groups. The standardized precision is

```text
R / (R + (1/p − 1) × ((1 − q) × U + q × V)).
```

Sum the precision at each distinct positive score weighted by the recall increment at that score. The gap is AP(A) minus AP(B). The reported shift is the gap at q = 0.5 minus its value at zero. A sign change of the gap indicates an ordering reversal. A shift alone does not imply one. Native AP uses the observed mix and all records, so it can differ from the standardized result.

## Uncertainty and limits

Each threshold contribution is monotone between two mixture values. Taking the lower and upper endpoint for each term before summing gives conservative bounds on the curve between grid points. Those are deterministic bounds for the current sample. The separate two-score cluster bootstrap reports a pointwise interval and a maximum-deviation band over 41 grid points. The multi-score comparison adds a common bootstrap margin across pairs and intervals. The default joint run uses 5,000 draws. It withholds a decision if fewer than 95% of draws are usable or if either required group type is represented in fewer than 20 clusters. An unresolved comparison is not an equivalence test.

All workflows (`audit`, `joint`, `forecast`, and `trial`) default to the MFASS reference case fraction `902/24792` and accept `--prevalence` strictly between zero and one. Use matching fractions when comparing results; `trial` records the chosen `case_fraction` inside `receipt.json` and enforces it at evaluation time. In the forecast, scores are transformed to percentiles separately by batch. The primary rule multiplies the A-only forecast by one half. The symmetric rule averages the two calibrated probabilities before computing and halving the shift. A negative `error_minus_zero` means smaller absolute error than a constant zero shift on this target. The zero rule is retained even when other methods perform worse.

The receipt binds the training and unlabeled target files, four package modules (`engine.py`, `forecast.py`, `stable.py`, `trial.py`), the locked `case_fraction`, and the resulting estimates. An independently retained digest is essential. File hashes alone cannot prove a timestamp, blinding or absence of prior access. This software is for aggregate research evaluation. It provides no clinical recommendation.
