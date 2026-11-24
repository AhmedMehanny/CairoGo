# CairoGo V4 - Submission and uncertainty FAQ

The **official deadline is 10 December 2026**, at 23:59 Cairo time. **Teams must consist of 4 or 5 students** (invalid sizes are not accepted as final submissions; teams of 6 are not permitted). Use `CairoGo_Assignment.pdf` for the full five-part rubric.

## Exactly two assignments

**Assignment 1 - Individual (5):** every student creates `I_<8-digit-student-ID>.zip` with exactly `foundation.ipynb`, `foundation_answers.json`, `memo.yaml` at ZIP root. The notebook is executed, generated JSON has correct student_id/version, and memo scenario/slice follow your own last four digits.

**Assignment 2 - Team (10):** leader uploads `T_<8-digit-leader-ID>.zip` once. Required root files: `team_analysis.ipynb`, `results.json`, `holdout_predictions.csv`, `segments.csv`, `team.csv`, `README.md`, `predict.py`, `decisions.csv`, `policy.py`, `DECISION_RULES.json`, `customer_history.csv`; `service/app.py`, `service/Dockerfile`, `service/requirements.txt`, `service/test_request.py`, `service/README_SERVICE.md`; `dashboard/summary.json`, `dashboard/dashboard.png`, and EITHER `dashboard/app.py` OR `dashboard/index.html`. Include the model/config artifacts your predictor uses. No enclosing ZIP root directory.

## Output format and field meanings

- `team.csv`: one column `student_id`; 4-5 UNIQUE eight-digit IDs (a team of 6 is not allowed; correct an invalid roster before submission), leader on the first row.
- `holdout_predictions.csv`: exactly `trip_id,p_fail`; one row for each public holdout request; numeric finite p_fail between 0 and 1, no duplicates.
- `segments.csv`: exactly `customer_id,cluster`; exactly one row per customer present in `trips.csv`; cluster numeric integer labels; distinct solutions are permitted.
- `decisions.csv`: exactly `trip_id,action,p_fail,completed_trips,est_loss,est_benefit`; one action per public request; action names and costs fixed in DECISION_NOTES; capacity is floor(15% of the batch), budget is 3 EGP times batch size.
- `customer_history.csv`: exactly `customer_id,completed_trips`, generated with the supplied build_history.py and permitted data. New customers count as zero.
- `DECISION_RULES.json`: copy unchanged from decision_starter.
- `policy.py`: must implement the supplied CLI on public and unseen input; never hardcode public IDs.
- `results.json`: exact required keys and subkeys from RESULTS_SCHEMA.md; use its templates; evidence and interpretations may be different across valid teams.
- `service/`: functioning FastAPI GET /health and POST /predict, /decide; pinned requirements and submitted Dockerfile.
- `dashboard/`: Streamlit/Gradio app OR a static HTML report, matching `summary.json` and screenshot; public deployment not graded.
- `README.md`: repository URL, final prediction model/policy and short recommendation; no raw private data.

## What two correct teams MAY do differently

Two valid teams may choose different feature sets, hyperparameters, model families for final deployment, K-means features/k (with justification), segment labels, thresholds/calibration approaches and action policies. An honest worse NN or Local-k or no segment-based benefit is not an error. Differences are assessed through the stated metrics, constraints, reproducibility and explanation.

What CANNOT differ: required algorithm comparisons, input/output schemas, the version assignment, using no post-request features, no hidden labels, action costs/effect assumptions, 15% capacity, 3N EGP budget, fixed Foundation splits/seeds, and ZIP structure.

The team component is normally awarded equally. A confirmed substantial non-contribution case may be reviewed and an individual adjustment approved by the course coordinator, with supporting evidence and a review opportunity.

## Before upload

Run `python check_submission.py individual I_<ID>.zip` OR `python check_submission.py team T_<leaderID>.zip <unpacked_CairoGo_pack_folder>` and wait for `OK`. It validates structure, not ML quality.

**Team notebook:** `team_analysis.ipynb` records analysis/training for Tasks 1–7 and the decision experiments, or imports local supporting `.py` scripts. No additional mark is assigned, but it is required for reproducibility, spot checks and grade appeals. Do not include raw input data or secrets in notebook outputs.

**Join format:** `join.unmatched_before` is the *fraction* of rows before repair: e.g. 86 mismatches among 1,000 rows → `0.086` (NOT `8.6`). The team scorer also accepts an equivalent row count for backward compatibility.

**Holdout:** `self_reported_holdout_recall` is your estimated generalisation recall from labelled validation data, not a measurable holdout outcome. It will not be used as proof of misconduct when it differs from the true hidden score.
