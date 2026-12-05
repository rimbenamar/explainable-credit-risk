"""Shared preprocessing and versioned inference contract."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
FEATURES = ["checking_status", "duration", "credit_history", "purpose", "credit_amount", "savings", "employment", "installment_rate", "personal_status", "other_debtors", "residence_since", "property", "age", "other_installment_plans", "housing", "existing_credits", "job", "dependents", "telephone", "foreign_worker"]
NUM = ["duration", "credit_amount", "installment_rate", "residence_since", "age", "existing_credits", "dependents"]
CAT = [c for c in FEATURES if c not in NUM]


def load_data():
    df = pd.read_csv(ROOT / "data/german.data", sep=r"\s+", names=FEATURES + ["target"])
    return df[FEATURES], (df.target == 2).astype(int)


def encode(preprocessor, frame):
    return pd.DataFrame(preprocessor.transform(frame), columns=preprocessor.get_feature_names_out())


def aggregate(values, names):
    """Sum one-hot contributions per original feature, preserving additivity."""
    out = np.zeros((len(values), len(FEATURES)))
    for j, name in enumerate(names):
        raw = name.split("__", 1)[1]
        feature = next(c for c in sorted(FEATURES, key=len, reverse=True) if raw == c or raw.startswith(c + "_"))
        out[:, FEATURES.index(feature)] += values[:, j]
    return out


def bundle():
    return joblib.load(ART / "bundle.joblib")


def explain(b, frame):
    x = encode(b["preprocessor"], frame)
    sv = b["explainer"](x)
    contributions = aggregate(sv.values, x.columns)
    margins = b["model"].predict(x, output_margin=True)
    if not np.allclose(sv.base_values + contributions.sum(axis=1), margins, atol=1e-4):
        raise RuntimeError("SHAP additivity failed")
    return b["model"].predict_proba(x)[:, 1], contributions, np.asarray(sv.base_values)


def predict(b, row):
    p, contributions, base = explain(b, pd.DataFrame([row], columns=FEATURES))
    factors = sorted(zip(FEATURES, map(float, contributions[0])), key=lambda x: abs(x[1]), reverse=True)
    return {"model_version": b["version"], "registry_version": b.get("registry_version"), "probability_default": float(p[0]), "prediction": int(p[0] >= 0.5), "base_log_odds": float(base[0]), "top_factors": [{"feature": f, "value": row[f], "shap": s, "direction": "increase" if s > 0 else "decrease" if s < 0 else "neutral"} for f, s in factors[:3]], "all_contributions": dict(factors), "unit": "log_odds"}


def schema():
    return json.loads((ART / "schema.json").read_text())
