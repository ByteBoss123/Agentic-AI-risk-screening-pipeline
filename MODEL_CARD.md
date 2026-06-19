# Model Card: TenantShield Risk Model v1.0

## Intended Use
Estimates the probability that a rental applicant represents elevated
default/payment risk, to support (not replace) a property manager's
decision on a rental application. This is a decision-support model, not an
autonomous decision-maker — see `policies/fair_housing_guidelines.md` for
the human-sign-off requirement.

## Training Data
1,000 historical applicant records (UCI Statlog German Credit Data),
reframed as tenant rental applications (`src/data_prep.py`). 800 train /
200 test, stratified split, ~30% positive (high-risk) class rate.

## Features Used
18 features covering credit history, savings, employment duration,
existing debt load, housing status, residence tenure, and requested
amount. Full list: `models/feature_columns.json`.

## Features Explicitly Excluded
`personal_status_sex` and `foreign_worker` — protected-class proxies under
US fair housing law. These are retained in a separate audit frame only,
never passed to the model (`src/train_model.py`, enforced and tested in
`tests/test_model.py::test_protected_attributes_excluded_from_features`).

## Performance (held-out test set, n=200)
| Metric | Value |
|---|---|
| ROC AUC | 0.785 |
| Precision (high-risk class) | 0.574 |
| Recall (high-risk class) | 0.650 |
| F1 (high-risk class) | 0.609 |

Confusion matrix: 111 true-negative, 29 false-positive, 21 false-negative,
39 true-positive.

## Fairness Audit — Known Limitation
Predicted high-risk rate by group on the held-out set, computed from
proxy attributes that were **not** used as model inputs:

| Attribute | Group | High-risk rate |
|---|---|---|
| foreign_worker | no | 16.7% |
| foreign_worker | yes | 34.5% |
| personal_status_sex | male: married/widowed | 16.7% |
| personal_status_sex | male: divorced/separated | 66.7% |

**This is a real, measured disparity** — the `foreign_worker = yes` group's
predicted high-risk rate is roughly 2.1x the `foreign_worker = no` group's,
despite the attribute itself being excluded from training. This is the
textbook proxy-discrimination failure mode the fair housing guidelines
warn about: correlated features (employment history length, residency
duration, guarantor presence) can reconstruct what the protected attribute
would have told the model.

**Mitigations currently in place:**
- `src/fairness_guardrails.py` forces any application touching a flagged
  proxy attribute into human review unless the model score is
  comfortably low-risk (`LOW_RISK_SAFE_THRESHOLD = 0.15`).
- `FairnessGuardrail.rolling_disparity_check()` re-runs this audit and
  raises a CI warning (see `.github/workflows/ci.yml`) any time a
  subgroup's rate exceeds 1.8x the lowest rate in its attribute group —
  this dataset's actual numbers trip that gate today.

**Mitigations NOT yet in place (documented as next steps, not shipped):**
- Reweighting or adversarial debiasing during training to reduce the
  underlying correlation, rather than only catching it at decision time.
- A larger, more representative training set — 1,000 records and a single
  geography is a meaningful limitation for a model this consequential.

## Retraining / Promotion Gate
A model artifact is only eligible to back a live SageMaker endpoint if it
passes `tests/test_model.py` (ROC AUC ≥ 0.70, high-risk recall ≥ 0.50) in
CI. The fairness disparity gate currently produces a warning, not a hard
CI failure — promoting it to a hard gate (block deploy until disparity is
resolved or explicitly waived by a compliance reviewer) is the top
priority next step for this model.
