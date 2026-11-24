# Memo 4 - "We found our VIP customers"
**From:** Head of Growth   **To:** Data team
I ran K-means on customer features and one cluster is obviously our VIPs. Please approve an expensive retention offer for it.
**Compute (per customer from `trips`: n trips, mean est_fare, night share (23-04h), cash share, premium share; K-means k=4, n_init=10, random_state=0):** e1 = adjusted Rand index between the clustering on raw features and on standardised features; e2 = share of customers in the largest raw cluster; e3 = share in the largest standardised cluster.

**Data slice:** use only rows with `trip_id % 4 == slice` in `trips` and `recent_labelled` (your slice is in MEMO_FORM.md).
