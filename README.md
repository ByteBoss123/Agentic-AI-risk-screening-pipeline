# TenantShield — AI-Powered Rental Application Screening Agent

An agentic AI system that automates the early stages of rental application
screening: document completeness checking, default-risk scoring, and
plain-language decision explanations, with mandatory human sign-off and a
fairness guardrail layer — built on an AWS-native stack (SageMaker for
training/serving, Bedrock for embeddings and generation).

## The real-world problem
Rental application screening in property management is slow and
inconsistent: property managers manually chase down documents, eyeball
credit history, and make case-by-case judgment calls that are hard to
audit later and easy to apply unevenly across applicants. That
inconsistency is also a fair-housing liability — informal, undocumented
reasoning is exactly what regulators scrutinize when a denial pattern
looks disparate across protected groups. TenantShield turns the first pass
of that process into a documented, policy-grounded, auditable pipeline,
while keeping a human as the only party who can finalize a decision.

## Architecture
```
Applicant data + documents
        |
        v
[1] Document completeness check  <-- RAG over policy docs (FAISS + Bedrock
        |                              Titan embeddings, local TF-IDF fallback)
        v
[2] Risk scoring  <-- XGBoost model, trained via SageMaker script-mode
        |              entry point (src/train_model.py), excludes
        |              protected-class proxy attributes from features
        v
[3] Fairness guardrail  <-- forces human review when a proxy attribute is
        |                    present and the score isn't comfortably low-risk
        v
[4] Decision routing: auto_approve / auto_decline / escalate_to_human
        |
        v
[5] Plain-language explanation  <-- Bedrock Claude, grounded in the
        |                            retrieved policy clause
        v
[6] Human reviewer sign-off (Streamlit UI)  <-- required before any
                                                  decision is communicated
        |
        v
[7] Audit log entry (governance record)
```

## Why the German Credit dataset
It's a real, audited financial-risk dataset whose attributes (credit
history, employment duration, savings, existing debt, housing status,
residence tenure) map directly onto what a property manager evaluates on a
rental application — and it contains two protected-class proxy columns
(`personal_status_sex`, `foreign_worker`) that make the fairness guardrail
demonstration concrete rather than hypothetical. See `MODEL_CARD.md` for
the actual measured disparity this surfaced.

## Run it locally
```bash
pip install -r requirements.txt
python src/data_prep.py        # builds train/test splits from data/data_raw.csv
python src/train_model.py      # trains the XGBoost risk model, writes models/
pytest tests/ -v               # promotion-gate tests
streamlit run app.py           # property-manager review dashboard
```

Everything above runs without AWS credentials (`BEDROCK_MODE=local`,
default). Set `BEDROCK_MODE=live` plus standard AWS credentials to route
embeddings and explanations through real Bedrock endpoints instead of the
local TF-IDF / templated fallback.

## Deploy to AWS for real
`src/sagemaker_launch.py` launches the exact same `src/train_model.py` as a
real SageMaker training job and deploys it to a real-time inference
endpoint:
```bash
python src/sagemaker_launch.py --role-arn <execution-role-arn> --bucket <s3-bucket> --deploy
```

## Project layout
```
src/
  data_prep.py          reframes the raw dataset, holds out protected proxies
  train_model.py         SageMaker script-mode training entry point
  sagemaker_launch.py     real AWS Estimator + endpoint deployment script
  bedrock_client.py       Bedrock embeddings + Claude wrapper, local fallback
  vector_store.py         FAISS index over policy documents
  fairness_guardrails.py  proxy-attribute escalation + disparity audit
  agent.py                end-to-end orchestration
app.py                   Streamlit reviewer dashboard
policies/                 synthetic eligibility + fair housing reference docs
tests/                    promotion-gate tests (model, agent, fairness)
.github/workflows/ci.yml  CI: train, test, fairness disparity warning
MODEL_CARD.md             governance documentation, known limitations
```

## Honest limitations
- The dataset is 1,000 records from one country's credit bureau context —
  not a substitute for a real, larger, geographically matched rental
  dataset.
- The fairness guardrail catches disparity at decision time; it does not
  fix the underlying correlation in the model itself (see `MODEL_CARD.md`
  "Mitigations NOT yet in place").
- The Bedrock/SageMaker integration code is written to the real AWS SDKs
  and is structurally correct, but was developed and tested in
  `BEDROCK_MODE=local` since this repo wasn't built against a billed AWS
  account — `sagemaker_launch.py` documents the exact live deployment path.
