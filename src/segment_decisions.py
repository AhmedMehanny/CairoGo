"""Member 4: compare segment-free and segment-informed decision policies.

Run from the repository root:
    python src/segment_decisions.py --pack CairoGo_pack_v16

The HGB model, customer history, and segments are built from trips.csv only.
recent_labelled.csv is used only to evaluate simulated validation benefit.
The public holdout is used only for the requested segment action table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import policy  # noqa: E402
from train import TARGET, build_model, build_preprocessor, prepare_features  # noqa: E402
from predict import FEATURES  # noqa: E402

SEED = 20261212
N_BOOTSTRAPS = 1000
SEGMENT_SHRINKAGE = 0.5


def _history_from_trips(trips: pd.DataFrame) -> pd.Series:
    completed = trips.loc[trips[TARGET].eq(0)].groupby("customer_id").size()
    completed.name = "completed_trips"
    return completed


def _loss_from_history(req: pd.DataFrame, history: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    completed, loss = policy.est_loss(req, history)
    return completed.astype(float), loss.astype(float)


def _segment_losses(segments: pd.DataFrame, history: pd.Series) -> pd.Series:
    profile = segments[["customer_id", "cluster"]].copy()
    trips = pd.to_numeric(profile.customer_id.map(history), errors="coerce").fillna(0).to_numpy(float)
    rules = policy.RULES["loss"]
    profile["base_loss"] = rules["base_loss"] + rules["per_completed_trip"] * np.minimum(
        trips, rules["trip_cap"]
    )
    return profile.groupby("cluster")["base_loss"].mean()


def _simulated_benefit(y: np.ndarray, actions: np.ndarray, loss: np.ndarray) -> np.ndarray:
    result = np.zeros(len(actions), dtype=float)
    for i, action in enumerate(actions):
        if action != "NO_ACTION":
            result[i] = (
                float(y[i]) * policy.EFF[action] * float(loss[i]) - policy.COST[action]
            )
    return result


def _claim(diff: float, std: float) -> str:
    if diff > 2 * std:
        return "helps"
    if diff < -2 * std:
        return "hurts"
    return "no_difference"


def _interpretation(claim: str, diff: float, std: float) -> str:
    if claim == "helps":
        outcome = "Segment information improves simulated benefit by more than two bootstrap standard deviations."
    elif claim == "hurts":
        outcome = "Segment information reduces simulated benefit by more than two bootstrap standard deviations."
    else:
        outcome = "The measured difference is within two bootstrap standard deviations, so there is no clear measurable effect."
    return (
        f"The segment-informed policy shrinks each customer's training-history loss halfway toward its segment mean. "
        f"Across labeled validation requests, the total simulated benefit difference was {diff:.2f} EGP, "
        f"with a request-bootstrap standard deviation of {std:.2f} EGP. {outcome}"
    )


def _public_segment_table(
    pack: Path,
    segments: pd.DataFrame,
    decisions_path: Path,
) -> list[dict]:
    holdout = pd.read_csv(pack / "holdout_inputs.csv")
    decisions = pd.read_csv(decisions_path)
    rows = holdout.merge(
        decisions[["trip_id", "est_loss", "action"]], on="trip_id", how="left", validate="one_to_one"
    )
    cluster_map = segments.set_index("customer_id")["cluster"]
    rows["cluster"] = pd.to_numeric(rows.customer_id.map(cluster_map), errors="coerce").fillna(-1).astype(int)
    rows["actioned"] = rows.action.ne("NO_ACTION").astype(float)
    table = rows.groupby("cluster").agg(
        n_requests=("trip_id", "size"),
        mean_est_loss=("est_loss", "mean"),
        share_actioned=("actioned", "mean"),
    ).reset_index()
    return [
        {
            "cluster": int(row.cluster),
            "n_requests": int(row.n_requests),
            "mean_est_loss": round(float(row.mean_est_loss), 2),
            "share_actioned": round(float(row.share_actioned), 4),
        }
        for row in table.itertuples(index=False)
    ]


def analyze(
    pack: Path,
    segments_path: Path,
    decisions_path: Path,
    n_bootstraps: int = N_BOOTSTRAPS,
) -> dict:
    trips = pd.read_csv(pack / "trips.csv")
    recent = pd.read_csv(pack / "recent_labelled.csv")
    trips["request_ts"] = pd.to_datetime(trips.request_ts, errors="coerce")
    recent["request_ts"] = pd.to_datetime(recent.request_ts, errors="coerce")
    trips = trips.dropna(subset=["request_ts", TARGET]).sort_values("request_ts").reset_index(drop=True)
    recent = recent.dropna(subset=["request_ts", TARGET]).sort_values("request_ts").reset_index(drop=True)

    # Fit all preprocessing and the model on trips only; recent labels are held out.
    preprocessor = build_preprocessor()
    x_train = preprocessor.fit_transform(prepare_features(trips))
    model = build_model().fit(x_train, trips[TARGET].astype(int).to_numpy())
    probabilities = model.predict_proba(preprocessor.transform(prepare_features(recent)))[:, 1]

    segments = pd.read_csv(segments_path)
    if list(segments.columns) != ["customer_id", "cluster"]:
        raise ValueError("segments.csv must have exactly customer_id,cluster columns")
    history = _history_from_trips(trips)
    _, individual_loss = _loss_from_history(recent, history)
    segment_mean_loss = _segment_losses(segments, history)
    validation_cluster = pd.to_numeric(
        recent.customer_id.map(segments.set_index("customer_id")["cluster"]), errors="coerce"
    )
    segment_target = validation_cluster.map(segment_mean_loss)
    # Unclustered/new customers retain their individual history estimate.
    segment_loss = np.where(
        segment_target.notna(),
        (1 - SEGMENT_SHRINKAGE) * individual_loss
        + SEGMENT_SHRINKAGE * segment_target.fillna(pd.Series(individual_loss, index=recent.index)).to_numpy(float),
        individual_loss,
    )

    without = policy.proposed(recent, probabilities, individual_loss)
    with_segments = policy.proposed(recent, probabilities, segment_loss)
    policy.check(recent, without)
    policy.check(recent, with_segments)

    y = recent[TARGET].astype(int).to_numpy()
    sim_without = _simulated_benefit(y, without, individual_loss)
    sim_with = _simulated_benefit(y, with_segments, individual_loss)
    request_differences = sim_with - sim_without
    difference = float(request_differences.sum())

    rng = np.random.default_rng(SEED)
    n = len(request_differences)
    bootstrap_totals = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        sample = rng.integers(0, n, size=n)
        bootstrap_totals[i] = request_differences[sample].sum()
    difference_std = float(bootstrap_totals.std(ddof=1))
    claim = _claim(difference, difference_std)

    segment_table = _public_segment_table(pack, segments, decisions_path)
    return {
        "validation": (
            "HGB trained on trips.csv only; evaluate on recent_labelled.csv; "
            "customer history and customer clusters built from trips.csv only; "
            "recent outcomes used only for simulated benefit; no holdout labels used"
        ),
        "policy_without_segments_sim": round(float(sim_without.sum()), 2),
        "policy_with_segments_sim": round(float(sim_with.sum()), 2),
        "difference": round(difference, 2),
        "difference_std": round(difference_std, 2),
        "claim": claim,
        "explanation": _interpretation(claim, difference, difference_std),
        "segment_table": segment_table,
    }


def write_results(results_path: Path, summary: dict) -> None:
    results = json.loads(results_path.read_text(encoding="utf-8-sig"))
    results.setdefault("decision", {})["segments_analysis"] = summary
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=ROOT / "CairoGo_pack_v16")
    parser.add_argument("--segments", type=Path, default=ROOT / "segments.csv")
    parser.add_argument("--decisions", type=Path, default=ROOT / "decisions.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results.json")
    parser.add_argument("--bootstraps", type=int, default=N_BOOTSTRAPS)
    args = parser.parse_args()

    summary = analyze(args.pack, args.segments, args.decisions, args.bootstraps)
    write_results(args.results, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
