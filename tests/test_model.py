"""Tests that the trained model meets a minimum quality bar and that
protected-class proxy attributes never reach the feature set - this is the
test a CI pipeline would run before allowing a model artifact to be
promoted to a SageMaker endpoint."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_model_artifact_exists():
    assert (ROOT / "models" / "tenant_risk_model.joblib").exists(), (
        "Run `python src/train_model.py` before testing."
    )


def test_metrics_meet_minimum_bar():
    with open(ROOT / "models" / "metrics.json") as f:
        metrics = json.load(f)
    assert metrics["roc_auc"] >= 0.70, f"ROC AUC {metrics['roc_auc']} below the 0.70 promotion gate"
    assert metrics["recall_high_risk"] >= 0.50, "High-risk recall too low to deploy safely"


def test_protected_attributes_excluded_from_features():
    with open(ROOT / "models" / "feature_columns.json") as f:
        meta = json.load(f)
    with open(ROOT / "models" / "metrics.json") as f:
        metrics = json.load(f)
    for protected_col in metrics["protected_attributes_excluded"]:
        assert protected_col not in meta["feature_cols"], (
            f"{protected_col} leaked into model features"
        )
