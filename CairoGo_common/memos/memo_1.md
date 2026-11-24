# Memo 1 - "AUC 1.0, ship it"
**From:** Senior ML Engineer   **To:** Data team
Our best model reaches AUC 1.0 in cross-validation. We should deploy it Sunday. I see no reason to wait.
**Compute (3-fold stratified CV, HGB 80 iterations lr 0.1, random_state 0, `trips`):** e1 = AUC using request-time features PLUS indicators (is-not-null) of every column not available at request time; e2 = AUC with request-time features only; e3 = AUC of `cancel_reason` is-not-null alone.

**Data slice:** use only rows with `trip_id % 4 == slice` in `trips` and `recent_labelled` (your slice is in MEMO_FORM.md).
