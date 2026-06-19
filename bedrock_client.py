"""
bedrock_client.py
------------------
Thin wrapper around AWS Bedrock for the two LLM-dependent pieces of
TenantShield:

1. Embeddings  -> amazon.titan-embed-text-v2:0  (used to index policy docs
   for retrieval)
2. Generation  -> anthropic.claude-3-5-sonnet (on Bedrock) for turning a
   structured decision object into a plain-language explanation the
   property manager (and, after human sign-off, the applicant) can read.

Why a wrapper instead of calling boto3 everywhere: it lets every other
module (vector_store.py, agent.py) stay cloud-agnostic, and it gives us one
place to flip between live Bedrock calls and a deterministic local fallback.
The fallback exists for two real reasons, not just convenience: (1) CI runs
and unit tests should not need live AWS credentials or incur Bedrock cost on
every push, and (2) this repo is a portfolio artifact built outside an AWS
account with billing enabled - the integration code is production-shaped and
the runtime behavior in BEDROCK_MODE=local is provided so it is runnable and
verifiable end-to-end without one.

Set BEDROCK_MODE=live and configure standard AWS credentials to call real
Bedrock endpoints; BEDROCK_MODE=local (the default) uses TF-IDF embeddings
and a templated explainer instead.
"""
import os
import re
from typing import List

import numpy as np

BEDROCK_MODE = os.environ.get("BEDROCK_MODE", "local")
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
GEN_MODEL_ID = "anthropic.claude-3-5-sonnet-20241022-v2:0"


class BedrockEmbeddingClient:
    """Wraps Bedrock Titan embeddings; falls back to a fitted TF-IDF vectorizer
    locally so the rest of the pipeline (FAISS, similarity search) is exercised
    identically in both modes."""

    def __init__(self):
        self.mode = BEDROCK_MODE
        if self.mode == "live":
            import boto3
            self._client = boto3.client("bedrock-runtime")
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(max_features=512)
            self._fitted = False

    def fit_local(self, corpus: List[str]):
        """Only used in local mode, to fit the TF-IDF vocabulary on the policy corpus."""
        if self.mode == "local":
            self._vectorizer.fit(corpus)
            self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.mode == "live":
            vectors = []
            for text in texts:
                resp = self._client.invoke_model(
                    modelId=EMBED_MODEL_ID,
                    body=_json_body({"inputText": text}),
                )
                vectors.append(_parse_embedding_response(resp))
            return np.array(vectors, dtype="float32")

        if not self._fitted:
            raise RuntimeError("Call fit_local(corpus) before embedding in local mode.")
        matrix = self._vectorizer.transform(texts).toarray().astype("float32")
        return matrix


class BedrockExplainerClient:
    """Wraps Bedrock Claude for generating a plain-language decision explanation.
    Local fallback uses a deterministic template so unit tests can assert on
    structure without needing network access or live credentials."""

    def __init__(self):
        self.mode = BEDROCK_MODE
        if self.mode == "live":
            import boto3
            self._client = boto3.client("bedrock-runtime")

    def explain_decision(self, decision_context: dict) -> str:
        if self.mode == "live":
            prompt = _build_prompt(decision_context)
            resp = self._client.invoke_model(
                modelId=GEN_MODEL_ID,
                body=_json_body({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 400,
                    "messages": [{"role": "user", "content": prompt}],
                }),
            )
            return _parse_claude_response(resp)
        return _local_template_explanation(decision_context)


def _json_body(payload: dict) -> bytes:
    import json
    return json.dumps(payload).encode("utf-8")


def _parse_embedding_response(resp) -> List[float]:
    import json
    body = json.loads(resp["body"].read())
    return body["embedding"]


def _parse_claude_response(resp) -> str:
    import json
    body = json.loads(resp["body"].read())
    return body["content"][0]["text"]


def _build_prompt(ctx: dict) -> str:
    return (
        "You are explaining a tenant rental-application screening decision to "
        "a property manager. Be specific, cite the policy clause provided, and "
        "do not reference protected-class attributes.\n\n"
        f"Decision context: {ctx}\n\n"
        "Write 3-4 sentences explaining the outcome, the key financial factors, "
        "and the next required action."
    )


def _local_template_explanation(ctx: dict) -> str:
    status = ctx.get("decision")
    score = ctx.get("risk_score")
    reasons = ctx.get("top_factors", [])
    reason_str = "; ".join(reasons) if reasons else "no single dominant factor"
    policy_clause = ctx.get("policy_clause", "the standard eligibility criteria")
    base = (
        f"Decision: {status}. Model risk score: {score:.2f}. "
        f"Primary drivers: {reason_str}. "
        f"This aligns with {policy_clause}."
    )
    if status == "escalate_to_human":
        base += " This case requires manual review before any decision is communicated."
    return re.sub(r"\s+", " ", base).strip()
