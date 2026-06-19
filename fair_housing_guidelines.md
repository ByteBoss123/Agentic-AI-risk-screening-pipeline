# Fair Housing & Responsible Screening Guidelines (Internal Reference)

This is an internal summary for engineering and operations use. It is not
legal advice and does not replace counsel review of jurisdiction-specific
rules.

## Protected Classes (Federal Fair Housing Act + common state additions)
Race, color, religion, sex, national origin, familial status, disability,
and (in many states) sexual orientation, gender identity, source of income,
and immigration/citizenship status.

## Screening Practices to Avoid
- Using zip code, name pattern, or language-of-application as a stand-in for
  national origin.
- Treating "foreign worker" or visa status as a negative scoring factor by
  itself; income stability and document verifiability are the legitimate
  underlying factors, not nationality.
- Applying different document requirements to applicants based on perceived
  family structure or marital status.
- Allowing a model to learn correlated proxies for a protected class even if
  the protected attribute itself is dropped from the feature set; periodic
  disparate-impact audits across protected groups are required regardless
  of whether the attribute was a direct model input.

## Required Controls for Any Automated Screening Tool
1. The protected-class attributes must never be used as direct model
   inputs.
2. A recurring fairness audit must compare outcome rates (approve / deny /
   escalate) across protected groups on a held-out sample.
3. Any statistically significant disparity must trigger a human policy
   review before the model is allowed to continue making automated
   decisions for the affected segment.
4. All automated decisions must be explainable in plain language and must
   cite the specific policy clause and financial factors that drove the
   outcome.
5. A human must review and countersign every decline and every approval
   before it is communicated to an applicant. Automation may pre-fill a
   recommendation; it may not be the final decision-maker.
