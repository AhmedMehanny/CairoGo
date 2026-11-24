# Memo 3 - "The model is fair and accurate"
**From:** Chief Risk Officer   **To:** Data team
The model flags 15% of requests, and its overall AUC is excellent. Every area is treated alike, so no further checks are needed.
**Compute (time split: last 14 days of `trips` as validation; HGB 80 iterations lr 0.1):** e1 = validation AUC in the worst pickup zone type (types with >75 validation trips and both classes); e2 = AUC in the best zone type; e3 = share of that worst type's validation requests that fall in the top-15% risk flags.

**Data slice:** use only rows with `trip_id % 4 == slice` in `trips` and `recent_labelled` (your slice is in MEMO_FORM.md).
