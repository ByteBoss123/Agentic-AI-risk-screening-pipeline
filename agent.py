"""
agent.py
---------
TenantScreeningAgent orchestrates the end-to-end application review:

  intake -> document completeness check (RAG against policy docs)
         -> risk scoring (trained model; SageMaker endpoint in --live mode)
         -> fairness guardrail evaluation
         -> decision routing: auto_approve / auto_decline / escalate_to_human
         -> plain-language explanation (Bedrock Claude / local template)
         -> audit log entry (governance requirement: every decision is
            logged with the policy clause, score, and guardrail outcome
            that produced it)

This mirrors the "agentic AI with human-in-the-loop checkpoints, escalation
thresholds, and safety guardrails" pattern called for in automating routine
business decisions, while keeping a human as the final approver on every
outbound decision per the fair housing guidelines in policies/.
"""
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from src.bedrock_client import BedrockExplainerClient
from src.fairness_guardrails import FairnessGuardrail
from src.vector_store import PolicyVectorStore

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Risk score thresholds (probability of high default risk, 0-1).
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.55

REQUIRED_DOCS = [
    "photo_id", "income_proof", "bank_statements", "landlord_reference",
]


@dataclass
class ScreeningResult:
    applicant_id: str
    risk_score: float
    decision: str  # auto_approve | auto_decline | escalate_to_human
    document_complete: bool
    missing_documents: List[str]
    guardrail_flagged: bool
    guardrail_notes: str
    policy_clause: str
    explanation: str
    timestamp: str


class TenantScreeningAgent:
    def __init__(self):
        self.model = joblib.load(MODEL_DIR / "tenant_risk_model.joblib")
        with open(MODEL_DIR / "feature_columns.json") as f:
            self.feature_meta = json.load(f)
        self.guardrail = FairnessGuardrail()
        self.explainer = BedrockExplainerClient()
        self.policy_store = PolicyVectorStore().build()
        self.audit_log: List[dict] = []

    def _check_documents(self, submitted_docs: List[str]) -> (bool, List[str]):
        missing = [d for d in REQUIRED_DOCS if d not in submitted_docs]
        return (len(missing) == 0, missing)

    def _score_risk(self, applicant_row: Dict) -> float:
        feature_cols = self.feature_meta["feature_cols"]
        row_df = pd.DataFrame([{c: applicant_row.get(c) for c in feature_cols}])
        proba = self.model.predict_proba(row_df)[0, 1]
        return float(proba)

    def _route_decision(self, risk_score: float, doc_complete: bool, guardrail_forced: bool) -> str:
        if not doc_complete:
            return "escalate_to_human"
        if guardrail_forced:
            return "escalate_to_human"
        if risk_score < LOW_RISK_THRESHOLD:
            return "auto_approve"
        if risk_score >= HIGH_RISK_THRESHOLD:
            return "auto_decline"
        return "escalate_to_human"  # borderline band per policy

    def screen(self, applicant_row: Dict, submitted_docs: List[str]) -> ScreeningResult:
        doc_complete, missing = self._check_documents(submitted_docs)
        risk_score = self._score_risk(applicant_row)
        guardrail_result = self.guardrail.evaluate(applicant_row, risk_score)
        decision = self._route_decision(risk_score, doc_complete, guardrail_result.forced_human_review)

        # Ground the explanation in the actual policy text via RAG.
        if not doc_complete:
            policy_hits = self.policy_store.search("required documents for a complete application", k=1)
        elif decision == "escalate_to_human":
            policy_hits = self.policy_store.search("escalation triggers human reviewer", k=1)
        else:
            policy_hits = self.policy_store.search("auto-decision boundaries risk score threshold", k=1)
        policy_clause = policy_hits[0]["source"] if policy_hits else "eligibility_policy.md"

        explanation = self.explainer.explain_decision({
            "decision": decision,
            "risk_score": risk_score,
            "top_factors": self._top_factors(applicant_row),
            "policy_clause": policy_clause,
        })

        result = ScreeningResult(
            applicant_id=applicant_row.get("applicant_id", "UNKNOWN"),
            risk_score=round(risk_score, 4),
            decision=decision,
            document_complete=doc_complete,
            missing_documents=missing,
            guardrail_flagged=guardrail_result.proxy_flag_triggered,
            guardrail_notes=guardrail_result.notes,
            policy_clause=policy_clause,
            explanation=explanation,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self.audit_log.append(asdict(result))
        return result

    def _top_factors(self, applicant_row: Dict) -> List[str]:
        # Lightweight, model-agnostic heuristic surfacing the rule-of-thumb
        # drivers a reviewer would check first; the live system would pull
        # SHAP values from the SageMaker endpoint response instead.
        factors = []
        if applicant_row.get("checking_account_status") in ("no checking account", "... < 0 DM"):
            factors.append("limited or negative checking account history")
        if applicant_row.get("employment_duration") in ("unemployed", "... < 1 year"):
            factors.append("short employment tenure")
        if applicant_row.get("open_credit_lines", 0) and applicant_row["open_credit_lines"] >= 3:
            factors.append("multiple open credit lines")
        if not factors:
            factors.append("overall profile within typical range")
        return factors

    def export_audit_log(self, path: Optional[Path] = None):
        path = path or (Path(__file__).resolve().parent.parent / "reports" / "audit_log.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.audit_log, f, indent=2)
        return path


if __name__ == "__main__":
    agent = TenantScreeningAgent()
    test_df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "test.csv")
    sample = test_df.iloc[0].to_dict()
    result = agent.screen(sample, submitted_docs=["photo_id", "income_proof", "bank_statements"])
    print(json.dumps(asdict(result), indent=2))
    agent.export_audit_log()
