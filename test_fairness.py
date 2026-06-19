"""Tests for the fairness guardrail - the control that forces human review
whenever a protected-class proxy attribute is present and the model's score
is not overwhelmingly low-risk, and the rolling disparity check that should
flag the real disparity observed in models/metrics.json."""
from src.fairness_guardrails import FairnessGuardrail, LOW_RISK_SAFE_THRESHOLD


def test_high_score_with_proxy_present_forces_human_review():
    guardrail = FairnessGuardrail()
    row = {"foreign_worker": "yes", "personal_status_sex": "male : single"}
    result = guardrail.evaluate(row, risk_score=0.5)
    assert result.proxy_flag_triggered is True
    assert result.forced_human_review is True


def test_very_low_score_with_proxy_present_can_skip_extra_review():
    guardrail = FairnessGuardrail()
    row = {"foreign_worker": "yes", "personal_status_sex": "male : single"}
    result = guardrail.evaluate(row, risk_score=LOW_RISK_SAFE_THRESHOLD - 0.05)
    assert result.proxy_flag_triggered is True
    assert result.forced_human_review is False


def test_disparity_check_flags_known_gap_pattern():
    guardrail = FairnessGuardrail()
    audit = {
        "foreign_worker": {"no": 0.1667, "yes": 0.3454},
    }
    warnings = guardrail.rolling_disparity_check(audit)
    assert len(warnings) == 1
    assert "foreign_worker" in warnings[0]
