"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import sys, os, pandas as pd
pack = sys.argv[1]
d = pd.concat([pd.read_csv(os.path.join(pack, "trips.csv")), pd.read_csv(os.path.join(pack, "recent_labelled.csv"))], ignore_index=True)
h = d[d.request_failed == 0].groupby("customer_id").size().rename("completed_trips").reset_index().sort_values("customer_id")
h.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_history.csv"), index=False)
print("wrote customer_history.csv")
