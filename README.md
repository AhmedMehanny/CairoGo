# CairoGo

Team submission for the CairoGo V4 assignment.

- Repository: https://github.com/AhmedMehanny/CairoGo
- Final prediction model: HistGradientBoostingClassifier, with the submitted preprocessing pipeline and request-time features in `models/`.
- Decision policy: the deterministic cost-aware policy in `policy.py`, with a budget shadow price of 0.2 EGP per EGP of action cost. It enforces the published 15% capacity, 3 EGP per request budget, action eligibility, and tie-breaking rules.

## Team contributions

Student ID cells are intentionally blank for the team to fill in.

### Part 1 — CairoGo Core

| Member   | Student ID | Assigned tasks                                                                            | Supporting notebook                                             |
| -------- | ---------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Member 1 | 20242016   | Tasks 1–2: data audit, joins, unit shift, leakage, confounding, and missingness.          | `notebooks/member1_audit.ipynb`; `notebooks/member1_test.ipynb` |
| Member 2 | 20230075   | Tasks 3 and 6: model comparisons and diagnosis/repair of the recent-period change.        | `notebooks/member2_models.ipynb`                                |
| Member 3 | 20230346   | Tasks 3b and 8: holdout risk ranking and reproducible predictor for new/unusual requests. | `notebooks/member3_prediction.ipynb`                            |
| Member 4 | 20230039   | Tasks 4 and 7: customer segmentation and review classification.                           | `notebooks/member4_analysis.ipynb`                              |
| Member 5 |  20230096  | Task 5: Local-k research and comparison with fixed-k.                                     | `notebooks/member5_local_k.ipynb`                               |

### Part 2 — Decision Policy

| Student ID | Assigned tasks                                                                                                                                                           |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
|  20230346  | Tasks 2.1–2.5: action eligibility and benefit calculations, capacity and budget limits, unseen-request policy, customer history and decisions, and baseline comparisons. |
|  20230039  | Tasks 2.6–2.9: calibration, Brier scores before/after, bootstrap interval for Recall@15, and missed-failure rates by pickup-zone type.                                   |
|  20230346  | Tasks 2.10–2.14: segment-free and segment-informed policies, simulated benefit difference and uncertainty, segment action table, and interpretation.                     |

### Part 3 — Service and Dashboard

| Student ID | Assigned tasks                                                                                               |
| ---------- | ------------------------------------------------------------------------------------------------------------ |
| 20230075   | Tasks 3.1–3.5: FastAPI service setup, GET `/health`, POST `/predict`, POST `/decide`, and consistency tests. |
| 20242016   | Tasks 3.6–3.9: Dockerfile/container, dashboard implementation, and summary and screenshot generation.        |

## Validation metrics

The HGB model comparison in results.json reports AUC 0.9196 and Recall@15 0.6136 from a chronological split of trips.csv only (20,863 training rows and 5,216 validation rows). The submitted prediction model was refitted on all labelled trips.csv and recent_labelled.csv data after applying the request-time repairs.
<!-- The HGB comparison in `results.json` (AUC 0.9196, Recall@15 0.6136) uses a chronological split of `trips.csv` only: 20,863 training rows and 5,216 validation rows. `models/train_report.json` reports a separate check of the final deployment model on the chronological split of `trips.csv` plus `recent_labelled.csv` after the request-time repairs: 23,604 training rows and 5,901 validation rows (AUC 0.9168, Recall@15 0.6440). The datasets, validation periods, and model configurations differ, so these values are not expected to be identical. The final saved model is refit on all labelled rows. -->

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
