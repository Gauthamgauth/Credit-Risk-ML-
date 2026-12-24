"""Shared code for training and prediction, so both always treat a loan the same way."""
from pathlib import Path

import joblib
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "Data" / "loan.csv"
DATA_ZIP = ROOT / "Data" / "archive (16).zip"
MODEL_PATH = ROOT / "models" / "credit_risk_pipeline.joblib"

GRADES = list("ABCDEFG")
# Categories with a natural order, listed from lowest to highest.
ORDERED = {
    "term": ["36 months", "60 months"],
    "grade": GRADES,
    "sub_grade": [f"{g}{n}" for g in GRADES for n in range(1, 6)],
    "emp_length": ["< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years",
                   "6 years", "7 years", "8 years", "9 years", "10+ years"],
}
# Categories without an order.
UNORDERED = ["home_ownership", "verification_status", "purpose", "addr_state",
             "initial_list_status", "application_type", "disbursement_method"]
CATEGORICAL = list(ORDERED) + UNORDERED


def prepare(loans, features):
    """Turn raw loan rows into the exact columns the model expects.

    Columns that are not supplied become missing values.
    """
    out = loans.reindex(columns=features).copy()
    for col in features:
        if col in CATEGORICAL:
            text = out[col].astype(object)
            # The raw file stores terms as " 36 months", with a leading space.
            out[col] = text.where(text.isna(), text.astype(str).str.strip())
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    return out


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run '1_EDA,risk pred.ipynb' first to train it.")
    try:
        return joblib.load(path)
    except (AttributeError, ImportError, ValueError) as error:
        raise RuntimeError(
            f"The saved model could not be opened with scikit-learn {sklearn.__version__}. "
            "Use the package versions in requirements.txt, or rerun '1_EDA,risk pred.ipynb' in this environment."
        ) from error


def predict_credit_risk(loans, bundle):
    """Return default probability and decision for one loan (dict) or many (DataFrame)."""
    if isinstance(loans, dict):
        loans = pd.DataFrame([loans])
    X = prepare(loans, bundle["features"])
    probability = bundle["pipeline"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {"default_probability": probability, "high_risk": probability >= bundle["threshold"]},
        index=loans.index,
    )
