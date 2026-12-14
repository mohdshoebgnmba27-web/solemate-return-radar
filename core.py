"""Data loading + return-risk model for SoleMate. Used by app.py and train.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "solemate_sales_dummy_500.csv"

# Features chosen by cross-validation: adding channel / segment / quantity / month
# lowered the score on 500 rows (more noise than signal).
FEATURES = ["city", "discount_pct", "product_category"]
LABELS = {"city": "City", "discount_pct": "Discount", "product_category": "Product category"}


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # stray empty columns
    df["order_date"] = pd.to_datetime(df["order_date"], dayfirst=True)
    df["returned_flag"] = (df["returned"].str.strip().str.lower() == "yes").astype(int)
    return df


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    X["discount_pct"] = X["discount_pct"].astype(int).astype(str) + "%"
    return X


def _pipeline() -> Pipeline:
    return Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ("lr", LogisticRegression(C=0.5, max_iter=1000)),
    ])


def train(df: pd.DataFrame) -> dict:
    X, y = make_X(df), df["returned_flag"]

    # Honest evaluation: repeated stratified CV
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1)
    aucs = cross_val_score(_pipeline(), X, y, cv=cv, scoring="roc_auc")

    # "If we flag the riskiest 20% of orders, how many returns do we catch?"
    oof = cross_val_predict(_pipeline(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            method="predict_proba")[:, 1]
    top = np.argsort(-oof)[: int(len(y) * 0.2)]
    capture = y.iloc[top].sum() / y.sum()

    model = _pipeline().fit(X, y)
    names = model.named_steps["ohe"].get_feature_names_out()
    coefs = dict(zip(names, model.named_steps["lr"].coef_[0]))

    # average contribution per feature, so we can say "above / below a typical order"
    avg = {f: float(np.mean([coefs.get(f"{f}_{v}", 0.0) for v in X[f]])) for f in FEATURES}

    return {
        "model": model, "coefs": coefs, "avg": avg,
        "base_rate": float(y.mean()),
        "auc_mean": float(aucs.mean()), "auc_std": float(aucs.std()),
        "capture_top20": float(capture),
        "levels": {f: sorted(X[f].unique(), key=lambda s: int(s[:-1]) if f == "discount_pct" else s) for f in FEATURES},
    }


def predict(info: dict, city: str, discount: int, category: str) -> float:
    row = pd.DataFrame([{"city": city, "discount_pct": f"{discount}%", "product_category": category}])
    return float(info["model"].predict_proba(row)[0, 1])


def drivers(info: dict, city: str, discount: int, category: str) -> list:
    """Log-odds push of each input relative to a typical order."""
    vals = {"city": city, "discount_pct": f"{discount}%", "product_category": category}
    out = []
    for f, v in vals.items():
        push = info["coefs"].get(f"{f}_{v}", 0.0) - info["avg"][f]
        out.append((f, v, float(push)))
    return sorted(out, key=lambda t: -abs(t[2]))
