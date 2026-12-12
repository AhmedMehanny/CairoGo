# CairoGo API service

Run these commands from the project root. Install the pinned packages in
service/requirements.txt in your Python environment first.

    python -m pip install -r service/requirements.txt
    python -m uvicorn service.app:app --host 127.0.0.1 --port 8000

The API exposes:

- GET /health → {"status":"ok"}
- POST /predict accepts {"records":[...]} and returns trip_id,p_fail predictions.
- POST /decide accepts {"records":[...]} and returns decisions and a batch summary.

Each record must contain the request-time columns accepted by the root
predict.py, including trip_id and request_ts. /decide applies the same root-level
policy.py to the submitted batch, so its capacity is floor(15% of the batch)
and its budget is 3 EGP times the batch size.

To check the endpoints and compare them with the command-line scripts:

    python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v16/holdout_inputs.csv

The check includes ordinary rows and unusual requests with a missing value,
an unknown zone, an unreadable timestamp, new customer/driver IDs, and an
unseen payment method. Estimated money amounts follow the published
assumptions; they are simulated estimates, not observed profit.
