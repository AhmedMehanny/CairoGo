# CairoGo

Team submission for the CairoGo V4 assignment.

- Repository: https://github.com/AhmedMehanny/CairoGo
- Final prediction model: HistGradientBoostingClassifier, with the submitted preprocessing pipeline and request-time features in `models/`.
- Decision policy: the deterministic cost-aware policy in `policy.py`, with a budget shadow price of 0.2 EGP per EGP of action cost. It enforces the published 15% capacity, 3 EGP per request budget, action eligibility, and tie-breaking rules.

## Team contributions

| Member | Student ID | Contribution |
| --- | --- | --- |
| Member 1 | 20242016 | Data audit and policy implementation; generated customer history and public-holdout decisions. |
| Member 2 | 20230346 | Model comparisons and decision calibration, uncertainty, and error-by-group analysis. |
| Member 3 | 20230039 | Prediction pipeline and FastAPI service, including endpoint parity checks. |
| Member 4 | 20230075 | Customer segmentation and segment-informed policy analysis. |
| Member 5 | 20230096 | Local-k evaluation, Docker setup, and operations dashboard. |

## Validation metrics

The HGB comparison in `results.json` (AUC 0.9196, Recall@15 0.6136) uses a chronological split of `trips.csv` only: 20,863 training rows and 5,216 validation rows. `models/train_report.json` reports a separate check of the final deployment model on the chronological split of `trips.csv` plus `recent_labelled.csv` after the request-time repairs: 23,604 training rows and 5,901 validation rows (AUC 0.9168, Recall@15 0.6440). The datasets, validation periods, and model configurations differ, so these values are not expected to be identical. The final saved model is refit on all labelled rows.

## Recommendation

Use the proposed policy as the operating default and monitor outcomes by customer segment. On labelled validation data, segment-informed decisions changed simulated benefit by +77 EGP with a bootstrap standard deviation of 141.5 EGP, so the evidence does not show a measurable segment lift. The public-holdout estimated benefit is 9,836.95 EGP under the assignment's stated assumptions; it is a simulation, not observed profit.

## Run

From the repository root, install the pinned service requirements, then run:

```bash
python predict.py --input requests.csv --output predictions.csv
python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv --summary dashboard/summary.json
```

Start the API with `python -m uvicorn service.app:app --host 127.0.0.1 --port 8000`. The dashboard is a Streamlit app in `dashboard/app.py`.

Run the dashboard from the repository root with `python -m streamlit run dashboard/app.py` (install `streamlit==1.60.0` in the environment first if needed).
