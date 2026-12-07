import argparse
from pathlib import Path
import joblib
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    repo_path = Path(__file__).resolve().parent.parent
    models_path = repo_path / "models"

    model = joblib.load(models_path / "model.joblib")
    preprocessor = joblib.load(models_path / "preprocessor.joblib")

    data = pd.read_csv(args.input)

    X = data[FEATURES].copy()

    # Conditional distance unit repair
    request_dates = pd.to_datetime(data["request_ts"], errors="coerce")

    affected_period = (
        (request_dates >= "2026-08-21") &
        (request_dates < "2026-09-04")
    )

    X.loc[affected_period, "distance_km"] *= 1.609344

    X_processed = preprocessor.transform(X)
    X_processed = X_processed.toarray() if hasattr(X_processed, "toarray") else X_processed
    probabilities = model.predict_proba(X_processed)[:, 1]

    output = pd.DataFrame({
        "trip_id": data["trip_id"],
        "p_fail": probabilities,
    })

    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()