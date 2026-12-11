
from pathlib import Path
import pandas as pd


def run_gates():
    reasons = []

    # Check the cleaned and imputed training dataset
    path = Path("data/train_imputed.csv")

    if not path.exists():
        return False, ["data/train_imputed.csv is missing; run Part A first"]

    df = pd.read_csv(path)

    # Check missing values after preprocessing
    if df.isna().any().any():
        reasons.append("Data quality: missing values remain after imputation")

    # Check whether the cancellation target exists
    if "cancelled" not in df.columns:
        reasons.append("Target column 'cancelled' is missing")
    else:
        target = df["cancelled"].dropna()

        if not set(target.unique()).issubset({0, 1}):
            reasons.append("Target is not binary")

        elif len(target) > 0:
            minority_share = min(target.mean(), 1 - target.mean())

            if minority_share < 0.05:
                reasons.append("Minority share below configurable 5% gate")

    ok = not reasons

    return ok, reasons or [
        "Basic data checks passed; execute model/output gates after training"
    ]
