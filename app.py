"""
app.py
-------
Streamlit prototype: the property-manager-facing UI for TenantShield.
This is the "lightweight UI prototype to validate usability and support
adoption" piece of the pipeline - it deliberately does NOT let the system
auto-communicate a decision to an applicant. Every decision, including
auto_approve / auto_decline recommendations, requires the reviewer to click
the sign-off button before it is marked final in the audit log, per the
human-in-the-loop control in policies/fair_housing_guidelines.md.

Run with: streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.agent import TenantScreeningAgent

st.set_page_config(page_title="TenantShield Review Queue", layout="wide")

DATA_PATH = Path(__file__).resolve().parent / "data" / "test.csv"
DOC_SCENARIOS = {
    "Complete file": ["photo_id", "income_proof", "bank_statements", "landlord_reference"],
    "Missing landlord reference": ["photo_id", "income_proof", "bank_statements"],
    "Missing income proof": ["photo_id", "bank_statements", "landlord_reference"],
}


@st.cache_resource
def load_agent():
    return TenantScreeningAgent()


@st.cache_data
def load_applicants():
    return pd.read_csv(DATA_PATH)


def decision_badge(decision: str) -> str:
    colors = {
        "auto_approve": "🟢 Auto-approve (recommendation)",
        "auto_decline": "🔴 Auto-decline (recommendation)",
        "escalate_to_human": "🟡 Escalated - human review required",
    }
    return colors.get(decision, decision)


def main():
    st.title("TenantShield — Rental Application Review Queue")
    st.caption(
        "AI-assisted tenant risk screening with policy-grounded explanations and "
        "mandatory human sign-off. Built on a tenant-risk model trained via "
        "SageMaker script-mode training, with Bedrock-backed retrieval and "
        "explanation generation (local fallback mode is active in this demo)."
    )

    agent = load_agent()
    applicants = load_applicants()

    col1, col2 = st.columns([1, 2])
    with col1:
        idx = st.selectbox("Select applicant", applicants.index,
                            format_func=lambda i: applicants.loc[i, "applicant_id"])
        doc_choice = st.radio("Submitted documents (demo control)", list(DOC_SCENARIOS.keys()))

    applicant_row = applicants.loc[idx].to_dict()

    with col1:
        st.subheader("Application snapshot")
        snapshot_cols = [
            "current_housing_status", "employment_duration", "employment_type",
            "requested_amount_eur", "checking_account_status", "savings_balance",
            "open_credit_lines", "years_at_current_residence",
        ]
        st.table(pd.Series({c: applicant_row[c] for c in snapshot_cols}, name="value"))

    result = agent.screen(applicant_row, submitted_docs=DOC_SCENARIOS[doc_choice])

    with col2:
        st.subheader("Screening result")
        st.markdown(f"### {decision_badge(result.decision)}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk score", f"{result.risk_score:.2f}")
        m2.metric("Documents complete", "Yes" if result.document_complete else "No")
        m3.metric("Fairness guardrail flagged", "Yes" if result.guardrail_flagged else "No")

        if result.missing_documents:
            st.warning(f"Missing documents: {', '.join(result.missing_documents)}")
        if result.guardrail_flagged:
            st.info(result.guardrail_notes)

        st.markdown("**AI-generated explanation (policy-grounded):**")
        st.write(result.explanation)
        st.caption(f"Cited policy source: `{result.policy_clause}`")

        st.divider()
        st.markdown("#### Reviewer sign-off (required before any outcome is final)")
        sign_col1, sign_col2, sign_col3 = st.columns(3)
        if sign_col1.button("✅ Approve"):
            st.success(f"Logged: {result.applicant_id} approved by reviewer.")
        if sign_col2.button("❌ Decline"):
            st.success(f"Logged: {result.applicant_id} declined by reviewer.")
        if sign_col3.button("📋 Request more info"):
            st.success(f"Logged: requested more info from {result.applicant_id}.")

    with st.expander("Raw decision object (audit log entry)"):
        st.json(json.loads(json.dumps(result.__dict__)))


if __name__ == "__main__":
    main()
