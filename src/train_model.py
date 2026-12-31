"""
train_model.py
---------------
SageMaker script-mode training entry point for the TenantShield risk model.

This follows the standard AWS SageMaker training contract: it reads input
data from the SM_CHANNEL_TRAIN directory (or a local default when run outside
SageMaker), writes the trained model artifact to SM_MODEL_DIR, and accepts
hyperparameters as CLI args (the same args SageMaker injects when you launch
a sagemaker.sklearn.estimator.SKLearn / Estimator job with
`hyperparameters={...}`).

Local run:      python src/train_model.py
SageMaker run:  see src/sagemaker_launch.py for the Estimator definition that
                points at this same file as entry_point.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.data_prep import PROTECTED_PROXY_COLS

ID_COLS = ["applicant_id"]
LABEL_COL = "default_risk_flag"


def parse_args():
    parser = argparse.ArgumentParser()
    # Hyperparameters - mirrors what would be passed via SageMaker's
    # Estimator(hyperparameters={...}) at job launch time.
    parser.add_argument("--n-estimators", type=int, default=150)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--scale-pos-weight", type=float, default=2.3)  # class imbalance: ~30% positive

    # SageMaker injects these via environment variables. Defaults let the
    # same script run locally for development/testing.
    parser.add_argument("--model-dir", type=str,
                         default=os.environ.get("SM_MODEL_DIR", "models"))
    parser.add_argument("--train", type=str,
                         default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    parser.add_argument("--test", type=str,
                         default=os.environ.get("SM_CHANNEL_TEST", "data"))
    return parser.parse_args()


def build_pipeline(categorical_cols, numeric_cols, args):
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="passthrough",
    )
    model = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        scale_pos_weight=args.scale_pos_weight,
        eval_metric="auc",
        random_state=42,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def main():
    args = parse_args()

    train_df = pd.read_csv(Path(args.train) / "train.csv")
    test_df = pd.read_csv(Path(args.test) / "test.csv")

    # Drop applicant_id and protected proxy attributes before training.
    # These are never seen by the model - they are only used downstream by
    # the fairness guardrail to audit whether *outcomes* correlate with them.
    drop_cols = ID_COLS + PROTECTED_PROXY_COLS + [LABEL_COL]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    numeric_cols = train_df[feature_cols].select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    X_train, y_train = train_df[feature_cols], train_df[LABEL_COL]
    X_test, y_test = test_df[feature_cols], test_df[LABEL_COL]

    pipeline = build_pipeline(categorical_cols, numeric_cols, args)
    pipeline.fit(X_train, y_train)

    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, y_pred_proba), 4),
        "precision_high_risk": round(precision_score(y_test, y_pred), 4),
        "recall_high_risk": round(recall_score(y_test, y_pred), 4),
        "f1_high_risk": round(f1_score(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_features": len(feature_cols),
        "protected_attributes_excluded": PROTECTED_PROXY_COLS,
        "hyperparameters": vars(args),
    }

    # --- Fairness audit on the held-out test set (uses proxies ONLY for audit,
    # never for prediction) ---
    audit_df = test_df[PROTECTED_PROXY_COLS].copy()
    audit_df["predicted_high_risk"] = y_pred
    fairness_audit = {}
    for col in PROTECTED_PROXY_COLS:
        rates = audit_df.groupby(col)["predicted_high_risk"].mean().round(4).to_dict()
        fairness_audit[col] = rates
    metrics["fairness_audit_high_risk_rate_by_group"] = fairness_audit

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "tenant_risk_model.joblib")
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(model_dir / "feature_columns.json", "w") as f:
        json.dump({"feature_cols": feature_cols, "categorical_cols": categorical_cols}, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
