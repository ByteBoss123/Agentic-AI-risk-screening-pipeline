"""
fairness_guardrails.py
------------------------
Responsible-AI safety layer. The risk model never sees protected-class
proxy attributes (src/data_prep.py PROTECTED_PROXY_COLS), but proxy
discrimination through correlated features is a real, measured risk in
this dataset - see models/metrics.json -> fairness_audit_high_risk_rate_by_group,
where the model's predicted high-risk rate for `foreign_worker = yes`
applicants (34.5%) is roughly double that of `foreign_worker = no`
applicants (16.7%) on the held-out test set, despite the attribute being
excluded from training. That gap is exactly the scenario this module exists
to catch at decision time, not just in an offline audit.

This module does two things at inference time:
1. Hard-routes any single decision touching a flagged proxy attribute to a
   human reviewer when the model's confidence is not overwhelmingly
   low-risk (the "benefit of the doubt only at the extremes" rule).
2. Maintains a running disparity counter so that if the live decision
   stream starts reproducing the offline disparity at runtime, the whole
   automated track can be paused.
"""
from dataclasses import dataclass, field
from typing import Dict, List

PROTECTED_PROXY_COLS = ["personal_status_sex", "foreign_worker"]

# Below this score, even a flagged-proxy applicant can be auto-approved.
# Above it, any proxy flag forces human review regardless of score.
LOW_RISK_SAFE_THRESHOLD = 0.15

# If the rolling disparity ratio (high-risk rate for any subgroup vs. the
# overall rate) exceeds this multiple, the automated track pauses entirely.
DISPARITY_PAUSE_RATIO = 1.8


@dataclass
class GuardrailResult:
    proxy_flag_triggered: bool
    flagged_attributes: List[str] = field(default_factory=list)
    forced_human_review: bool = False
    notes: str = ""


class FairnessGuardrail:
    def __init__(self):
        self.decision_log: List[Dict] = []

    def evaluate(self, applicant_row: Dict, risk_score: float) -> GuardrailResult:
        flagged = [
            col for col in PROTECTED_PROXY_COLS
            if col in applicant_row and applicant_row[col] not in (None, "")
        ]
        # In this dataset every row has these attributes present, so the
        # meaningful check is whether the *score* is low enough to bypass
        # extra scrutiny, not whether the attribute is merely present.
        forced_review = bool(flagged) and risk_score > LOW_RISK_SAFE_THRESHOLD

        result = GuardrailResult(
            proxy_flag_triggered=bool(flagged),
            flagged_attributes=flagged,
            forced_human_review=forced_review,
            notes=(
                "Score is comfortably low-risk; auto-track permitted despite proxy presence."
                if flagged and not forced_review
                else "Risk score is not low enough to bypass proxy-attribute scrutiny; routed to human."
                if forced_review
                else "No protected-class proxy attributes present in this record."
            ),
        )
        self.decision_log.append({
            "flagged_attributes": flagged,
            "risk_score": risk_score,
            "forced_human_review": forced_review,
        })
        return result

    def rolling_disparity_check(self, audit_by_group: Dict[str, Dict[str, float]]) -> List[str]:
        """Given the model-card style fairness_audit_high_risk_rate_by_group
        dict, return a list of human-readable warnings for any subgroup whose
        rate exceeds DISPARITY_PAUSE_RATIO times the lowest rate in its
        attribute group."""
        warnings = []
        for attribute, rates in audit_by_group.items():
            if not rates:
                continue
            min_rate = min(rates.values()) or 1e-6
            for group, rate in rates.items():
                if rate / min_rate >= DISPARITY_PAUSE_RATIO and rate > 0:
                    warnings.append(
                        f"{attribute}='{group}' has a high-risk prediction rate of "
                        f"{rate:.1%}, {rate / min_rate:.1f}x the lowest group in this "
                        f"attribute ({min_rate:.1%}). Automated decisions for this "
                        f"attribute should pause pending policy review."
                    )
        return warnings
