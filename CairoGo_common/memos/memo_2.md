# Memo 2 - "CV says 0.95"
**From:** Head of Operations   **To:** Data team
Cross-validation gives 0.95 AUC, so next month's performance will be 0.95. Please sign off the forecast for the board.
**Compute (HGB 80 iterations lr 0.1, request-time features):** e1 = 3-fold stratified random CV AUC on `trips`; e2 = AUC when trained on all of `trips` and evaluated on `recent_labelled` WITHOUT any fixes; e3 = e1 - e2.

**Data slice:** use only rows with `trip_id % 4 == slice` in `trips` and `recent_labelled` (your slice is in MEMO_FORM.md).
