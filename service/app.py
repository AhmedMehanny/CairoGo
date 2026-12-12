"""FastAPI wrapper around the team's root-level predict.py and policy.py."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PREDICT = ROOT / "predict.py"
POLICY = ROOT / "policy.py"


class Batch(BaseModel):
    records: list[dict[str, Any]]


app = FastAPI(title="CairoGo Risk & Decision API", version="4.0")


def _run(command: list[str], what: str) -> None:
    try:
        result = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=300, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=500, detail=f"{what} timed out") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout or f"{what} failed")[-1000:]
        raise HTTPException(status_code=500, detail=detail)


def _predict(records: list[dict[str, Any]], temp_dir: Path) -> tuple[Path, Path, pd.DataFrame]:
    if not records:
        raise HTTPException(status_code=400, detail="records must not be empty")
    if not PREDICT.is_file():
        raise HTTPException(status_code=500, detail="predict.py not found at the team root")

    input_path, prediction_path = temp_dir / "input.csv", temp_dir / "predictions.csv"
    pd.DataFrame(records).to_csv(input_path, index=False)
    _run(
        [sys.executable, str(PREDICT), "--input", str(input_path), "--output", str(prediction_path)],
        "predict.py",
    )
    predictions = pd.read_csv(prediction_path)
    if list(predictions.columns) != ["trip_id", "p_fail"]:
        raise HTTPException(status_code=500, detail="predict.py output must have columns trip_id,p_fail")
    if len(predictions) != len(records) or predictions["trip_id"].duplicated().any():
        raise HTTPException(status_code=500, detail="predict.py must return one prediction per request")
    return input_path, prediction_path, predictions


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch) -> dict[str, list[dict[str, Any]]]:
    with tempfile.TemporaryDirectory(prefix="cairogo-") as directory:
        _, _, predictions = _predict(batch.records, Path(directory))
        return {"predictions": predictions.to_dict(orient="records")}


@app.post("/decide")
def decide(batch: Batch) -> dict[str, Any]:
    if not POLICY.is_file():
        raise HTTPException(status_code=500, detail="policy.py not found at the team root")
    with tempfile.TemporaryDirectory(prefix="cairogo-") as directory:
        temp_dir = Path(directory)
        input_path, prediction_path, _ = _predict(batch.records, temp_dir)
        decision_path, summary_path = temp_dir / "decisions.csv", temp_dir / "summary.json"
        _run(
            [
                sys.executable, str(POLICY),
                "--input", str(input_path),
                "--predictions", str(prediction_path),
                "--output", str(decision_path),
                "--summary", str(summary_path),
            ],
            "policy.py",
        )
        decisions = pd.read_csv(decision_path)
        expected_columns = ["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"]
        if list(decisions.columns) != expected_columns:
            raise HTTPException(status_code=500, detail="policy.py returned an unexpected decision schema")
        # completed_trips stays in policy.csv, while the published API schema omits it.
        response_columns = ["trip_id", "action", "p_fail", "est_loss", "est_benefit"]
        return {
            "decisions": decisions[response_columns].to_dict(orient="records"),
            "summary": json.loads(summary_path.read_text(encoding="utf-8")),
        }
