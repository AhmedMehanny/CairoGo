import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


FEATURES = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "pickup_zone",
    "dropoff_zone",
    "weather",
    "payment_method",
    "service_level",
]

NUMERIC_FEATURES = [
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
]

# Unit repair: from this day on, distance_km is recorded in miles
SHIFT_DAY = "2026-08-21"
MILES_TO_KM = 1.609344

# Legacy zone names -> official zone names (from zones.csv)
ZONE_MAPPING = {
    "Madinaty": "Madinaty District",
    "Obour": "Obour District",
    "Qalyub": "Qalyub District",
}


def normalize_zone(series):
    # strip spaces (keep missing values as they are), then apply the mapping
    cleaned = series.apply(lambda v: v.strip() if isinstance(v, str) else v)
    return cleaned.replace(ZONE_MAPPING)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    for candidate in (script_dir, script_dir / "models", script_dir.parent / "models"):
        if (candidate / "model.joblib").exists() and (candidate / "preprocessor.joblib").exists():
            models_path = candidate
            break
    else:
        raise FileNotFoundError("model.joblib / preprocessor.joblib not found next to predict.py")

    model = joblib.load(models_path / "model.joblib")
    preprocessor = joblib.load(models_path / "preprocessor.joblib")

    data = pd.read_csv(args.input)

    required = ["trip_id", "request_ts"] + FEATURES
    missing_columns = [c for c in required if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Input is missing required columns: {missing_columns}")

    X = data[FEATURES].copy()

    # Bad or non-finite numbers become NaN (the fitted imputer handles them)
    for column in NUMERIC_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Zone names: legacy -> official
    for column in ("pickup_zone", "dropoff_zone"):
        X[column] = normalize_zone(X[column])

    # Distance unit repair (every request on or after SHIFT_DAY)
    request_dates = pd.to_datetime(data["request_ts"], errors="coerce")
    if getattr(request_dates.dt, "tz", None) is not None:
        request_dates = request_dates.dt.tz_localize(None)
    after_shift = (request_dates >= pd.Timestamp(SHIFT_DAY)) | request_dates.isna()
    X.loc[after_shift, "distance_km"] *= MILES_TO_KM

    X_processed = preprocessor.transform(X)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()

    probabilities = model.predict_proba(X_processed)[:, 1]

    output = pd.DataFrame({
        "trip_id": data["trip_id"],
        "p_fail": probabilities,
    })
    output["p_fail"] = output["p_fail"].fillna(0.2).clip(0.0, 1.0)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
