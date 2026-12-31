# Property Eligibility & Document Checklist

## Required Documents for a Complete Application
A rental application is **complete** only when the following are on file:
1. Government-issued photo ID
2. Proof of income for the last 2 pay periods (pay stub, offer letter, or
   self-employment tax return)
3. Most recent 2 months of bank statements
4. Prior landlord reference (waived for first-time renters under 24 months
   of credit history)
5. Co-signer/guarantor documents, only if income-to-rent ratio is below 2.5x

## Minimum Eligibility Criteria
- Combined household income must be at least 2.5x the monthly rent, OR a
  qualifying co-signer/guarantor must be on file.
- No more than 2 open derogatory marks (collections, charge-offs) in the
  trailing 24 months, unless accompanied by a written explanation.
- Applicant must have at least 6 months of consecutive employment history,
  OR a guarantor, OR savings reserves equal to 3 months of rent.

## Escalation Triggers (must route to a human reviewer, cannot be auto-denied)
- Any application where the automated risk score is "borderline" (between
  the low-risk and high-risk thresholds defined in the model card).
- Any application flagged by the fairness guardrail as touching a
  protected-class proxy signal.
- Any application where required documents are present but inconsistent
  (e.g., stated income does not match bank statement deposits).
- Any application from an applicant who has submitted a request for
  reasonable accommodation.

## Auto-Decision Boundaries
- Risk score below the low-risk threshold AND application complete AND no
  guardrail flags -> system may generate a provisional approval, but final
  approval still requires a human sign-off per company policy.
- Risk score above the high-risk threshold with no guardrail flags and a
  complete application -> system may generate a provisional decline with a
  documented, income/credit-based reason. A human reviewer must confirm
  before the decline is communicated to the applicant.
