# Memo 0 - "Long trips are faster"
**From:** VP Customer Promise   **To:** Data team
Our trip data is clear: the longer the trip, the shorter it takes. Marketing wants to promise customers 15% shorter ETAs on trips over 10 km starting next week. Please confirm.
**Compute (from `trips`, completed trips only, minutes per km):** e1 = overall OLS slope of `actual_trip_time_min` on `distance_km`; e2 = average of the same slope computed inside each pickup zone type (types with >200 trips); e3 = share of downtown+midtown pickups among trips shorter than 5 km.

**Data slice:** use only rows with `trip_id % 4 == slice` in `trips` and `recent_labelled` (your slice is in MEMO_FORM.md).
