"""
data_prep.py
------------
Loads the raw applicant dataset (UCI Statlog German Credit Data) and reframes it
as a tenant rental-application risk dataset for TenantShield.

Why this dataset: it is a real, audited financial-risk dataset of German
applicants with attributes (credit history, employment duration, savings,
existing debt, housing status, age, residence duration) that map directly
onto what a property manager evaluates on a rental application. Two columns
(`personal_status_sex`, `foreign_worker`) are protected-class proxies under
US fair housing law - they are intentionally excluded from the model's
feature set and instead routed through the fairness guardrail layer
(see src/fairness_guardrails.py).
"""
import json
import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "data_raw.csv"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data"

# Columns we will NOT let the risk model train on, even though they exist in
# the raw data. They are retained in a separate frame purely so the fairness
# guardrail can audit decisions for disparate impact.
PROTECTED_PROXY_COLS = ["personal_status_sex", "foreign_worker"]

RENAME_MAP = {
    "status": "checking_account_status",
    "duration": "loan_duration_months",
    "credit_history": "credit_history",
    "purpose": "stated_purpose",
    "amount": "requested_amount_eur",
    "savings": "savings_balance",
    "employment_duration": "employment_duration",
    "installment_rate": "income_pct_committed",
    "personal_status_sex": "personal_status_sex",
    "other_debtors": "co_signer_guarantor",
    "present_residence": "years_at_current_residence",
    "property": "property_assets",
    "age": "applicant_age",
    "other_installment_plans": "other_active_payment_plans",
    "housing": "current_housing_status",
    "number_credits": "open_credit_lines",
    "job": "employment_type",
    "people_liable": "dependents_count",
    "telephone": "has_phone_on_file",
    "foreign_worker": "foreign_worker",
    "credit_risk": "risk_label",  # 1 = good/low-risk, 0 = bad/high-risk in this dataset
}


def load_and_reframe() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    df = df.rename(columns=RENAME_MAP)

    # Original encoding: credit_risk 1 = good (low risk), 0 = bad (high risk).
    # We flip to a "default_risk_flag" where 1 = HIGH risk, matching the
    # semantics a tenant screening model should expose (predict the bad case).
    df["default_risk_flag"] = 1 - df["risk_label"]
    df = df.drop(columns=["risk_label"])

    # Synthetic, deterministic applicant IDs for traceability in the audit log.
    df.insert(0, "applicant_id", [f"APP-{i:04d}" for i in range(1, len(df) + 1)])

    return df


def train_test_split_and_save(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["default_risk_flag"]
    )
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    summary = {
        "n_total": len(df),
        "n_train": len(train_df),
        "n_test": len(test_df),
        "positive_rate_total": round(df["default_risk_flag"].mean(), 4),
        "positive_rate_train": round(train_df["default_risk_flag"].mean(), 4),
        "positive_rate_test": round(test_df["default_risk_flag"].mean(), 4),
        "protected_proxy_columns_excluded_from_model": PROTECTED_PROXY_COLS,
    }
    with open(PROCESSED_DIR / "data_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    df = load_and_reframe()
    df.to_csv(PROCESSED_DIR / "tenant_applications_full.csv", index=False)
    summary = train_test_split_and_save(df)
    print(json.dumps(summary, indent=2))
