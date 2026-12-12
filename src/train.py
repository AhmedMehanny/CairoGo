import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Reuse the exact same constants and zone function as root predict.py
REPO_PATH = Path(__file__).resolve().parent.parent
if str(REPO_PATH) not in sys.path:
    sys.path.insert(0, str(REPO_PATH))

from predict import (  # noqa: E402
    FEATURES,
    MILES_TO_KM,
    NUMERIC_FEATURES,
    SHIFT_DAY,
    normalize_zone,
)

CATEGORICAL_FEATURES = [f for f in FEATURES if f not in NUMERIC_FEATURES]
TARGET = "request_failed"
SEED = 42


def prepare_features(data):
    """Same three steps as predict.py: numbers, zone names, unit repair."""
    X = data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for column in ("pickup_zone", "dropoff_zone"):
        X[column] = normalize_zone(X[column])
    request_dates = pd.to_datetime(data["request_ts"], errors="coerce")
    if getattr(request_dates.dt, "tz", None) is not None:
        request_dates = request_dates.dt.tz_localize(None)
    X.loc[request_dates >= pd.Timestamp(SHIFT_DAY), "distance_km"] *= MILES_TO_KM
    return X


def recall_at_top(y_true, p, share=0.15):
    k = int(np.ceil(share * len(y_true)))
    top = np.argsort(-p)[:k]
    return float(y_true[top].sum() / y_true.sum())


def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def build_model():
    return HistGradientBoostingClassifier(random_state=SEED)


def resolve_data_dir(pack_arg=None):
    if pack_arg:
        return Path(pack_arg)
    pack_dir = REPO_PATH / "CairoGo_pack_v16"
    if (pack_dir / "trips.csv").exists():
        return pack_dir
    return REPO_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", default=None, help="Path to CairoGo_pack_v16 folder")
    args = parser.parse_args()

    data_dir = resolve_data_dir(args.pack)
    models_path = REPO_PATH / "models"
    models_path.mkdir(exist_ok=True)

    trips = pd.read_csv(data_dir / "trips.csv")
    recent = pd.read_csv(data_dir / "recent_labelled.csv")
    data = pd.concat([trips, recent], ignore_index=True)
    data["request_ts"] = pd.to_datetime(data["request_ts"], errors="coerce")
    data = data.dropna(subset=["request_ts", TARGET])
    data = data.sort_values("request_ts").reset_index(drop=True)

    X = prepare_features(data)
    y = data[TARGET].astype(int).to_numpy()

    # ---- time-based validation: train on earlier 80%, validate on later 20% ----
    split = int(0.8 * len(data))
    pre = build_preprocessor()
    model = build_model()
    X_train = pre.fit_transform(X.iloc[:split])   # fit on TRAIN only
    model.fit(X_train, y[:split])
    p_val = model.predict_proba(pre.transform(X.iloc[split:]))[:, 1]

    auc = float(roc_auc_score(y[split:], p_val))
    recall15 = recall_at_top(y[split:], p_val)
    print(f"Validation AUC: {auc:.4f}")
    print(f"Validation recall@top15%: {recall15:.4f}")

    # ---- final model: refit on ALL labelled data ----
    pre = build_preprocessor()
    model = build_model()
    model.fit(pre.fit_transform(X), y)

    joblib.dump(model, models_path / "model.joblib")
    joblib.dump(pre, models_path / "preprocessor.joblib")
    with open(models_path / "train_report.json", "w", encoding="utf-8") as f:
        json.dump({
            "val_auc": round(auc, 4),
            "val_recall_at_15": round(recall15, 4),
            "n_train_for_validation": split,
            "n_validation": len(data) - split,
            "validation_scope": (
                "Separate deployment-model check: chronological 80/20 split over "
                "trips.csv plus recent_labelled.csv after request-time repairs; "
                "distinct from the trips-only cross-model comparison in results.json."
            ),
            "sklearn_version": sklearn.__version__,
        }, f, indent=2)
    print("Saved model.joblib, preprocessor.joblib, train_report.json")


if __name__ == "__main__":
    main()
