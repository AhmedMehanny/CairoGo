"""Validation-only calibration and reliability analysis for CairoGo Part 2.

The base HGB model is fitted on the earlier 80% of labelled requests. The
chronological validation tail is split in half: the first half fits a Platt
calibrator, and the second half is used only for reported metrics.

Run from the team root:
    python src/reliability.py --pack CairoGo_pack_v16 --results results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss
from sklearn.linear_model import LogisticRegression

from train import TARGET, build_model, build_preprocessor, prepare_features
from predict import FEATURES


SEED = 20261212
BOOTSTRAPS = 1000


def _platt_fit(p: np.ndarray, y: np.ndarray) -> LogisticRegression:
    # Platt scaling fits a logistic map to the model's log-odds.
    z = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return LogisticRegression(solver="lbfgs", random_state=SEED).fit(z, y)


def _platt_apply(calibrator: LogisticRegression, p: np.ndarray) -> np.ndarray:
    z = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return calibrator.predict_proba(z)[:, 1]


def _recall_at_15(y: np.ndarray, p: np.ndarray, ids: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.sum() == 0:
        return 0.0
    k = max(1, int(np.ceil(0.15 * len(y))))
    order = np.lexsort((np.asarray(ids), -p))
    return float(y[order[:k]].sum() / y.sum())


def _bootstrap_recall_ci(y: np.ndarray, p: np.ndarray, ids: np.ndarray,
                         n_resamples: int = BOOTSTRAPS) -> tuple[float, float, float]:
    rng = np.random.default_rng(SEED)
    n = len(y)
    values = []
    for _ in range(n_resamples):
        sample = rng.integers(0, n, size=n)
        # Use the sampled row position to make tied scores deterministic.
        values.append(_recall_at_15(y[sample], p[sample], np.arange(n)))
    return (
        _recall_at_15(y, p, ids),
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def _zone_errors(validation: pd.DataFrame, y: np.ndarray, p: np.ndarray,
                 zones: pd.DataFrame) -> tuple[dict[str, float], str]:
    zone_map = zones.drop_duplicates("zone_name").set_index("zone_name")["zone_type"]
    legacy_map = zones.dropna(subset=["legacy_name"]).set_index("legacy_name")["zone_name"].to_dict()
    pickup = validation["pickup_zone"].replace(legacy_map)
    group = pickup.map(zone_map).fillna("unknown").astype(str).to_numpy()
    n_top = max(1, int(np.ceil(0.15 * len(validation))))
    top = np.zeros(len(validation), dtype=bool)
    top[np.lexsort((validation["trip_id"].to_numpy(), -p))[:n_top]] = True

    all_groups = sorted(set(zone_map.dropna().astype(str)) | set(group))
    miss_rate: dict[str, float] = {}
    for name in all_groups:
        mask = group == name
        failures = mask & (y == 1)
        count = int(failures.sum())
        miss_rate[name] = float(((~top) & failures).sum() / count) if count else 0.0
    worst = max((g for g in all_groups if np.any((group == g) & (y == 1))),
                key=lambda g: miss_rate[g], default="")
    return miss_rate, worst


def analyze(pack_dir: Path, n_resamples: int = BOOTSTRAPS) -> dict:
    trips = pd.read_csv(pack_dir / "trips.csv")
    recent = pd.read_csv(pack_dir / "recent_labelled.csv")
    zones = pd.read_csv(pack_dir / "zones.csv")
    data = pd.concat([trips, recent], ignore_index=True)
    data["request_ts"] = pd.to_datetime(data["request_ts"], errors="coerce")
    data = data.dropna(subset=["request_ts", TARGET]).sort_values("request_ts").reset_index(drop=True)

    # The same chronological 80/20 split used for the team's HGB validation.
    split = int(0.8 * len(data))
    train, validation = data.iloc[:split], data.iloc[split:]
    cut = len(validation) // 2
    calibration_rows, evaluation = validation.iloc[:cut], validation.iloc[cut:]

    pre = build_preprocessor()
    x_train = pre.fit_transform(prepare_features(train))
    model = build_model().fit(x_train, train[TARGET].astype(int).to_numpy())
    p_validation = model.predict_proba(pre.transform(prepare_features(validation)))[:, 1]

    y_cal = calibration_rows[TARGET].astype(int).to_numpy()
    p_cal = p_validation[:cut]
    y_eval = evaluation[TARGET].astype(int).to_numpy()
    p_before = p_validation[cut:]
    ids = evaluation["trip_id"].to_numpy()
    calibrator = _platt_fit(p_cal, y_cal)
    p_after = _platt_apply(calibrator, p_before)

    brier_before = float(brier_score_loss(y_eval, p_before))
    brier_after = float(brier_score_loss(y_eval, p_after))
    point, lo, hi = _bootstrap_recall_ci(y_eval, p_after, ids, n_resamples)
    miss_rate, worst = _zone_errors(evaluation, y_eval, p_after, zones)

    # Quantile-bin reliability table helps inspect calibration without exposing raw rows.
    bins = pd.qcut(pd.Series(p_before), q=10, duplicates="drop")
    table = pd.DataFrame({"bin": bins, "p_before": p_before, "p_after": p_after, "failed": y_eval})
    reliability = table.groupby("bin", observed=True).agg(
        n=("failed", "size"), observed_rate=("failed", "mean"),
        mean_p_before=("p_before", "mean"), mean_p_after=("p_after", "mean"),
    ).round(4)
    return {
        "calibration": {
            "method": "Platt scaling (logistic regression on validation log-odds)",
            "split": "chronological 80/20 model split; first half of the 20% tail fits calibration, second half evaluates",
            "brier_before": round(brier_before, 6),
            "brier_after": round(brier_after, 6),
        },
        "uncertainty": {
            "metric": "recall_at_15",
            "point": round(point, 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "method": "percentile bootstrap over evaluation requests",
            "n_resamples": int(n_resamples),
        },
        "error_by_group": {
            "group": "pickup_zone_type",
            "miss_rate": {k: round(v, 6) for k, v in miss_rate.items()},
            "worst_group": worst,
        },
        "reliability_table": reliability.reset_index().astype({"bin": str}).to_dict(orient="records"),
        "evaluation_rows": int(len(evaluation)),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=repo / "CairoGo_pack_v16")
    parser.add_argument("--results", type=Path, default=repo / "results.json")
    parser.add_argument("--bootstraps", type=int, default=BOOTSTRAPS)
    args = parser.parse_args()

    out = analyze(args.pack, args.bootstraps)
    results = json.loads(args.results.read_text(encoding="utf-8-sig"))
    decision = results.setdefault("decision", {})
    for key in ("calibration", "uncertainty", "error_by_group"):
        decision[key] = out[key]
    args.results.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("calibration", "uncertainty", "error_by_group")}, indent=2))
    print("\nCalibration reliability bins (evaluation half):")
    print(pd.DataFrame(out["reliability_table"]).to_string(index=False))


if __name__ == "__main__":
    main()
