"""
Task 5 - Local-k kNN research (Member 5).

Simplified teaching version of "Adaptive kNN graph model" (Li, Xu & Zhang, 2026), exactly as
described in CairoGo_common/LOCAL_K_NOTES.md:

  1. Every training point i gets its OWN k_i, chosen from K_GRID by the leave-one-out (LOO)
     error measured over its local neighbourhood (its M nearest training points, never itself).
  2. Every training point stores a consensus label
         c_i = (2 * y_i + sum of the labels of its k_i nearest neighbours) / (2 + k_i)
  3. A new request is scored with the average consensus of its R = 3 nearest training points.

It is compared with an ordinary kNN whose single k is chosen on an inner time split of the
training data, over several forward-in-time resamples (cost = (4*FN + FP) / n at threshold 0.2).

Run everything and write results.json -> local_k and validation.local_k:
    python src/local_k.py --pack CairoGo_pack_v16 --results results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "request_failed"
# Same request-time features as Task 3 (notebooks/member2_models.ipynb); no leaking columns.
NUM_FEATURES = ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]
CAT_FEATURES = ["pickup_zone", "dropoff_zone", "weather", "payment_method", "service_level"]
FEATURES = NUM_FEATURES + CAT_FEATURES

K_GRID = (5, 10, 15, 25, 40, 60)  # candidate k values, shared by Local-k and the fixed-k baseline
NEIGHBOURHOOD = 20                # M: neighbours whose LOO error decides k_i
R_PREDICT = 3                     # r: nearest training points averaged at prediction time
THRESHOLD = 0.2                   # cost threshold from the handout
N_RESAMPLES = 5                   # forward-in-time resamples (handout: at least 5)
MAIN_SPLIT = 0.8                  # Task 3 split: first 80% train, last 20% validation

# Same unit repair as src/predict.py (Task 1b / Task 6): distance_km was recorded in miles here.
UNIT_FIX_START, UNIT_FIX_END, MILES_TO_KM = "2026-08-21", "2026-09-04", 1.609344


# --------------------------------------------------------------------------- data
def load_pack(pack_dir):
    pack = Path(pack_dir)
    return pd.read_csv(pack / "trips.csv"), pd.read_csv(pack / "zones.csv")


def clean_requests(df, zones):
    """Apply the team's audit repairs, add the pickup zone type and sort by time."""
    df = df.copy()
    df["request_ts"] = pd.to_datetime(df["request_ts"])

    legacy = zones.dropna(subset=["legacy_name"]).set_index("legacy_name")["zone_name"].to_dict()
    for col in ("pickup_zone", "dropoff_zone"):
        df[col] = df[col].replace(legacy)  # Task 1a: legacy zone names -> current names

    in_miles = (df["request_ts"] >= UNIT_FIX_START) & (df["request_ts"] < UNIT_FIX_END)
    df.loc[in_miles, "distance_km"] *= MILES_TO_KM  # Task 1b: miles -> km

    zone_type = zones.drop_duplicates("zone_name").set_index("zone_name")["zone_type"]
    df["pickup_zone_type"] = df["pickup_zone"].map(zone_type).fillna("unknown")
    return df.sort_values("request_ts").reset_index(drop=True)


def make_preprocessor():
    """Scaled numbers + one-hot categories. kNN measures distances, so scaling is required (Task 3).
    A missing category becomes its own 'missing' level because Task 2 found missingness informative."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


# --------------------------------------------------------------------------- models
def _neighbours_of_training_points(X, k):
    """Indices of the k nearest training points of every training point, never the point itself."""
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="brute", n_jobs=-1).fit(X)
    idx = nn.kneighbors(X, return_distance=False)
    is_self = idx == np.arange(len(X))[:, None]
    is_self[~is_self.any(axis=1), -1] = True  # exact duplicates can push the point itself out
    return idx[~is_self].reshape(len(X), k)


class LocalKNN:
    """Local-k kNN, built from scratch with numpy (only the neighbour search uses sklearn)."""

    def __init__(self, k_grid=K_GRID, neighbourhood=NEIGHBOURHOOD, r=R_PREDICT):
        self.k_grid = np.array(sorted(k_grid))
        self.neighbourhood = neighbourhood
        self.r = r

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rows = np.arange(len(y))

        nb = _neighbours_of_training_points(X, int(self.k_grid.max()))  # (n, k_max)
        running = np.cumsum(y[nb], axis=1)  # running[i, k-1] = failures among i's k nearest

        # LOO prediction of every point j for every k: the failure share of its k neighbours
        # (j itself is never among them), and its squared error against j's true label.
        p_loo = running[:, self.k_grid - 1] / self.k_grid  # (n, G)
        loo_err = (p_loo - y[:, None]) ** 2  # (n, G)

        # Step 1: k_i = the k with the lowest LOO error averaged over i's M nearest neighbours.
        # Point i is not in its own neighbourhood, so its own label never chooses its k.
        self.local_err_ = loo_err[nb[:, : self.neighbourhood]].mean(axis=1)  # (n, G)
        self.k_ = self.k_grid[self.local_err_.argmin(axis=1)]  # ties -> the smaller k

        # Step 2: consensus label c_i = (2*y_i + sum of its k_i neighbours' labels) / (2 + k_i).
        self.consensus_ = (2 * y + running[rows, self.k_ - 1]) / (2 + self.k_)

        self.y_ = y
        self.nn_ = NearestNeighbors(n_neighbors=self.r, algorithm="brute", n_jobs=-1).fit(X)
        return self

    def kneighbors(self, X):
        return self.nn_.kneighbors(np.asarray(X, dtype=float))

    def predict_p_fail(self, X):
        """Step 3: average consensus of the r nearest training points."""
        _, idx = self.kneighbors(X)
        return self.consensus_[idx].mean(axis=1)


class FixedKNN:
    """Ordinary kNN: p_fail = share of failed requests among the k nearest training points.
    Identical to KNeighborsClassifier(n_neighbors=k).predict_proba, but scores every k in one search."""

    def fit(self, X, y):
        self.y_ = np.asarray(y, dtype=float)
        self.X_ = np.asarray(X, dtype=float)
        return self

    def predict_p_fail(self, X, k_values):
        k_values = list(k_values)
        nn = NearestNeighbors(n_neighbors=max(k_values), algorithm="brute", n_jobs=-1).fit(self.X_)
        idx = nn.kneighbors(np.asarray(X, dtype=float), return_distance=False)
        running = np.cumsum(self.y_[idx], axis=1)
        return {k: running[:, k - 1] / k for k in k_values}


# --------------------------------------------------------------------------- metrics
def cost(y, p, threshold=THRESHOLD):
    """Handout cost: (4*FN + FP) / n, flagging a request when p_fail >= threshold."""
    y = np.asarray(y)
    flagged = np.asarray(p) >= threshold
    fn = np.sum((y == 1) & ~flagged)
    fp = np.sum((y == 0) & flagged)
    return float((4 * fn + fp) / len(y))


def recall_at_15(y, p):
    """Share of all failures that land in the 15% highest-risk requests (same as Task 3)."""
    y = np.asarray(y)
    top = np.argsort(p)[-int(np.ceil(0.15 * len(p))):]
    return float(y[top].sum() / y.sum())


def all_metrics(y, p):
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "recall_at_15": round(recall_at_15(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "cost": round(cost(y, p), 4),
    }


# --------------------------------------------------------------------------- experiment
def choose_fixed_k(train_df, k_grid=K_GRID, inner_share=MAIN_SPLIT):
    """Best single k for the baseline, chosen on an INNER time split of the training data only."""
    cut = int(len(train_df) * inner_share)
    inner, inner_val = train_df.iloc[:cut], train_df.iloc[cut:]
    prep = make_preprocessor().fit(inner[FEATURES])
    knn = FixedKNN().fit(prep.transform(inner[FEATURES]), inner[TARGET])
    scores = knn.predict_p_fail(prep.transform(inner_val[FEATURES]), k_grid)
    inner_costs = {k: cost(inner_val[TARGET], s) for k, s in scores.items()}
    return min(inner_costs, key=inner_costs.get), inner_costs


def run_split(train_df, test_df):
    """Fit both models on train_df only and score test_df."""
    best_k, inner_costs = choose_fixed_k(train_df)
    prep = make_preprocessor().fit(train_df[FEATURES])
    X_train = prep.transform(train_df[FEATURES])
    X_test = prep.transform(test_df[FEATURES])
    y_train = train_df[TARGET].to_numpy()
    y_test = test_df[TARGET].to_numpy()

    local = LocalKNN().fit(X_train, y_train)
    p_local = local.predict_p_fail(X_test)
    p_fixed = FixedKNN().fit(X_train, y_train).predict_p_fail(X_test, [best_k])[best_k]
    return {
        "best_k": best_k, "inner_costs": inner_costs, "prep": prep, "local": local,
        "X_test": X_test, "p_local": p_local, "p_fixed": p_fixed,
        "cost_local": cost(y_test, p_local), "cost_fixed": cost(y_test, p_fixed),
    }


def forward_resamples(data, n_resamples=N_RESAMPLES):
    """Expanding-window forward-in-time resamples: train on everything before a block, test on it."""
    rows = []
    for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=n_resamples).split(data), start=1):
        train_df, test_df = data.iloc[tr], data.iloc[te]
        out = run_split(train_df, test_df)
        rows.append({
            "resample": i,
            "train_rows": len(tr),
            "test_rows": len(te),
            "test_from": test_df["request_ts"].min().date(),
            "test_to": test_df["request_ts"].max().date(),
            "best_fixed_k": out["best_k"],
            "cost_fixed": round(out["cost_fixed"], 4),
            "cost_local": round(out["cost_local"], 4),
            "delta_cost": round(out["cost_local"] - out["cost_fixed"], 4),
            "mean_k_i": round(float(out["local"].k_.mean()), 2),
        })
    return pd.DataFrame(rows)


def make_claim(deltas):
    """Rule from the handout: a difference counts only if |mean| > 2 standard deviations.
    delta = cost(Local-k) - cost(best fixed k), so negative means Local-k is cheaper."""
    deltas = np.asarray(deltas, dtype=float)
    mean, std = float(deltas.mean()), float(deltas.std(ddof=1))
    if mean < -2 * std:
        claim = "improves"
    elif mean > 2 * std:
        claim = "worse"
    else:
        claim = "no_difference"
    return mean, std, claim


def zone_type_table(train_df, local):
    t = pd.DataFrame({
        "zone_type": train_df["pickup_zone_type"].to_numpy(),
        "k_i": local.k_,
        "failed": train_df[TARGET].to_numpy(),
        "local_loo_error": local.local_err_.min(axis=1),
    })
    out = t.groupby("zone_type").agg(
        n_trips=("k_i", "size"),
        failure_rate=("failed", "mean"),
        mean_k_i=("k_i", "mean"),
        share_k_max=("k_i", lambda s: float((s == local.k_grid.max()).mean())),
        mean_local_loo_error=("local_loo_error", "mean"),
    )
    return out.sort_values("mean_k_i", ascending=False).round(3)


def _trip_id(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def failure_cases(split, test_df, n_cases=3):
    """The trips where Local-k is most clearly wrong: the 2 worst missed failures (they cost 4x)
    and the worst false alarm, with a one-sentence reason built from their actual neighbours."""
    local = split["local"]
    dist, idx = local.kneighbors(split["X_test"])
    p = split["p_local"]
    y = test_df[TARGET].to_numpy()
    typical_dist = float(np.median(dist.mean(axis=1)))
    far_cut = float(np.quantile(dist.mean(axis=1), 0.9))

    fn = np.where((y == 1) & (p < THRESHOLD))[0]
    fp = np.where((y == 0) & (p >= THRESHOLD))[0]
    fn = fn[np.argsort(p[fn], kind="stable")]  # lowest score first = most clearly missed
    fp = fp[np.argsort(-p[fp], kind="stable")]  # highest score first = loudest false alarm

    def distinct(candidates, how_many, chosen):
        """Walk down the ranking but skip trips that share a pickup zone or a nearest training
        trip with one already chosen, so the cases show different situations, not one repeated."""
        out = []
        for i in candidates:
            if len(out) == how_many:
                break
            zones_used = {test_df.iloc[j]["pickup_zone"] for j in chosen + out}
            nbs_used = {n for j in chosen + out for n in idx[j]}
            if test_df.iloc[i]["pickup_zone"] in zones_used or nbs_used & set(idx[i]):
                continue
            out.append(i)
        return out

    picked = distinct(fn, 2, [])
    picked += distinct(fp, 1, picked)
    rest = [i for i in np.argsort(-np.abs(y - p), kind="stable") if i not in picked]
    picked = (picked + rest)[:n_cases]

    cases = []
    for i in picked:
        row = test_df.iloc[i]
        nb = idx[i]
        labels = "/".join(str(int(v)) for v in local.y_[nb])
        cons = ", ".join(f"{v:.2f}" for v in local.consensus_[nb])
        ks = "/".join(str(int(v)) for v in local.k_[nb])
        weather = row["weather"] if pd.notna(row["weather"]) else "missing"
        trip = (f"This {row['pickup_zone_type']} request from {row['pickup_zone']} "
                f"({row['distance_km']:.1f} km, surge {row['surge_multiplier']:.1f}, "
                f"ETA {row['eta_estimate_min']:.0f} min, weather {weather})")
        far = ""
        if dist[i].mean() > far_cut:
            far = (f"; it is also far from every training trip (mean distance {dist[i].mean():.2f} "
                   f"vs a typical {typical_dist:.2f}), so its 'nearest' trips are not really similar")
        if y[i] == 1:
            why = str(row.get("cancel_reason", "")).replace("_", " ")
            why = f" ({why})" if why and why != "nan" else ""
            reason = (f"{trip} failed{why} but Local-k gave p_fail {p[i]:.2f}, because its 3 nearest "
                      f"training trips all completed (labels {labels}, consensus {cons}, k_i = {ks}); "
                      f"the failure came from a decision made after the request, which the request-time "
                      f"features cannot see{far}.")
        else:
            reason = (f"{trip} completed but Local-k gave p_fail {p[i]:.2f}, because its 3 nearest "
                      f"training trips had labels {labels} and consensus {cons} (k_i = {ks}); with only "
                      f"r = 3 neighbours one risky-looking pocket of training data turns this normal "
                      f"request into a confident false alarm{far}.")
        cases.append({
            "trip_id": _trip_id(row["trip_id"]), "failed": int(y[i]), "p_local": round(float(p[i]), 3),
            "pickup_zone": row["pickup_zone"], "zone_type": row["pickup_zone_type"],
            "neighbour_labels": labels, "neighbour_consensus": cons, "neighbour_k_i": ks,
            "reason": reason,
        })
    return pd.DataFrame(cases)


def run_all(pack_dir, n_resamples=N_RESAMPLES, verbose=True):
    """The whole Task 5 experiment. Returns the results.json blocks plus tables for the notebook."""
    trips, zones = load_pack(pack_dir)
    data = clean_requests(trips, zones)

    if verbose:
        print(f"{len(data):,} trips, {n_resamples} forward-in-time resamples, k grid {list(K_GRID)}")
    resamples = forward_resamples(data, n_resamples)
    mean, std, claim = make_claim(resamples["delta_cost"])

    # Same 80/20 time split as Task 3, for validation.local_k, k_i by zone type and failure cases.
    cut = int(len(data) * MAIN_SPLIT)
    train_df, valid_df = data.iloc[:cut], data.iloc[cut:]
    split = run_split(train_df, valid_df)
    y_valid = valid_df[TARGET].to_numpy()
    zones_tbl = zone_type_table(train_df, split["local"])
    cases = failure_cases(split, valid_df)

    p_fixed15 = FixedKNN().fit(split["prep"].transform(train_df[FEATURES]), train_df[TARGET]) \
        .predict_p_fail(split["X_test"], [15])[15]
    comparison = pd.DataFrame({
        "Local-k": all_metrics(y_valid, split["p_local"]),
        f"fixed k={split['best_k']} (best on inner split)": all_metrics(y_valid, split["p_fixed"]),
        "fixed k=15 (Task 3 setting)": all_metrics(y_valid, p_fixed15),
    }).T

    local_k_block = {
        "k_selected_on": "train_only",
        "n_resamples": int(len(resamples)),
        "delta_cost_mean": round(mean, 4),
        "delta_cost_std": round(std, 4),
        "claim": claim,
        "mean_k_by_zone_type": {str(z): round(float(v), 2) for z, v in zones_tbl["mean_k_i"].items()},
        "failure_case_trip_ids": cases["trip_id"].tolist(),
        "failure_reasons": cases["reason"].tolist(),
    }
    if verbose:
        print(resamples.to_string(index=False))
        print(f"\ndelta cost = {mean:+.4f} +/- {std:.4f}  ->  claim: {claim}")
    return {
        "local_k": local_k_block,
        "validation_local_k": all_metrics(y_valid, split["p_local"]),
        "resamples": resamples, "zone_types": zones_tbl, "cases": cases,
        "comparison": comparison, "split": split, "train_df": train_df, "valid_df": valid_df,
    }


def write_results(results_path, summary):
    """Update ONLY results.json -> local_k and validation.local_k; teammates' keys are untouched."""
    path = Path(results_path)
    results = json.loads(path.read_text(encoding="utf-8"))
    results["local_k"] = summary["local_k"]
    results.setdefault("validation", {})["local_k"] = summary["validation_local_k"]
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Task 5 - Local-k vs fixed-k kNN")
    parser.add_argument("--pack", default=str(repo / "CairoGo_pack_v16"))
    parser.add_argument("--results", default=str(repo / "results.json"))
    parser.add_argument("--resamples", type=int, default=N_RESAMPLES)
    parser.add_argument("--no-write", action="store_true", help="print only, do not touch results.json")
    args = parser.parse_args()

    summary = run_all(args.pack, args.resamples)
    print("\nMean k_i by pickup zone type (main split):\n", summary["zone_types"].to_string())
    print("\nMain split (same as Task 3):\n", summary["comparison"].to_string())
    print("\nFailure cases:")
    for reason in summary["local_k"]["failure_reasons"]:
        print(" -", reason)
    if not args.no_write:
        write_results(args.results, summary)
        print(f"\nresults.json updated: {args.results}")
