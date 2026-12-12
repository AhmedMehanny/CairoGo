"""Check API endpoints and parity with predict.py/policy.py.

Usage from the team root:
    python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v16/holdout_inputs.csv
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def request_json(url: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"} if data is not None else {}
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{url} returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}") from exc


def json_safe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
    return [
        {key: (value.item() if isinstance(value, np.generic) else value) for key, value in row.items()}
        for row in records
    ]


def add_unseen_cases(frame: pd.DataFrame) -> pd.DataFrame:
    edge = frame.head(6).copy().reset_index(drop=True)
    if len(edge) < 6:
        return edge
    edge.loc[0, "weather"] = None
    edge.loc[1, "pickup_zone"] = "Atlantis"
    edge.loc[2, "distance_km"] = None
    edge.loc[3, "request_ts"] = "not-a-timestamp"
    edge.loc[4, ["customer_id", "driver_id"]] = [999999999, 888888888]
    edge.loc[5, "payment_method"] = "unseen_test_method"
    first_new_id = int(pd.to_numeric(frame["trip_id"], errors="coerce").max()) + 1
    edge["trip_id"] = range(first_new_id, first_new_id + len(edge))
    return pd.concat([frame, edge], ignore_index=True)


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    health = request_json(base + "/health")
    if health != {"status": "ok"}:
        raise SystemExit(f"Unexpected /health response: {health}")
    print("GET /health: OK")
    if len(sys.argv) < 3:
        print("Pass holdout_inputs.csv to compare /predict and /decide with the scripts.")
        return

    source = Path(sys.argv[2]).resolve()
    frame = pd.read_csv(source).head(20)
    if frame.empty:
        raise SystemExit("Input CSV has no requests")
    records = json_safe_records(add_unseen_cases(frame))
    pred_response = request_json(base + "/predict", {"records": records})
    api_predictions = pd.DataFrame(pred_response.get("predictions", []))
    if list(api_predictions.columns) != ["trip_id", "p_fail"] or len(api_predictions) != len(records):
        raise SystemExit("POST /predict returned an invalid schema or row count")
    valid_p = api_predictions.p_fail.map(lambda x: math.isfinite(float(x)) and 0 <= float(x) <= 1)
    if not valid_p.all():
        raise SystemExit("POST /predict returned a probability outside [0, 1]")

    decide_response = request_json(base + "/decide", {"records": records})
    api_decisions = pd.DataFrame(decide_response.get("decisions", []))
    decision_fields = ["trip_id", "action", "p_fail", "est_loss", "est_benefit"]
    if list(api_decisions.columns) != decision_fields or len(api_decisions) != len(records):
        raise SystemExit("POST /decide returned an invalid schema or row count")

    with tempfile.TemporaryDirectory(prefix="cairogo-parity-") as directory:
        tmp = Path(directory)
        request_path, pred_path = tmp / "requests.csv", tmp / "predictions.csv"
        expected_decisions, expected_summary = tmp / "decisions.csv", tmp / "summary.json"
        pd.DataFrame(records).to_csv(request_path, index=False)
        subprocess.run(
            [sys.executable, str(ROOT / "predict.py"), "--input", str(request_path), "--output", str(pred_path)],
            cwd=ROOT, check=True,
        )
        expected_predictions = pd.read_csv(pred_path)
        np.testing.assert_allclose(api_predictions.p_fail, expected_predictions.p_fail, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(api_predictions.trip_id.astype(str), expected_predictions.trip_id.astype(str))
        print("POST /predict: valid output and matches predict.py, including unseen-value cases")

        subprocess.run(
            [
                sys.executable, str(ROOT / "policy.py"),
                "--input", str(request_path), "--predictions", str(pred_path),
                "--output", str(expected_decisions), "--summary", str(expected_summary),
            ],
            cwd=ROOT, check=True,
        )
        expected = pd.read_csv(expected_decisions)[decision_fields]
        np.testing.assert_array_equal(api_decisions.trip_id.astype(str), expected.trip_id.astype(str))
        if not api_decisions.action.equals(expected.action):
            raise SystemExit("POST /decide actions differ from policy.py")
        for column in ("p_fail", "est_loss", "est_benefit"):
            np.testing.assert_allclose(api_decisions[column], expected[column], rtol=0, atol=1e-9)
        print("POST /decide: valid output and matches policy.py, including unseen-value cases")

        expected_summary_data = json.loads(expected_summary.read_text(encoding="utf-8"))
        returned_summary = decide_response.get("summary", {})
        summary_fields = (
            "n_requests", "capacity", "budget", "n_actions", "actions_by_type",
            "total_cost", "est_benefit_total",
        )
        for key in summary_fields:
            if key not in returned_summary or returned_summary[key] != expected_summary_data[key]:
                raise SystemExit(f"POST /decide summary field {key!r} differs from policy.py")
    print("All service parity checks passed.")


if __name__ == "__main__":
    main()
