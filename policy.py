"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss'). Returns (completed_trips, loss)."""
    L = RULES["loss"]
    trips = pd.to_numeric(req.customer_id.map(history), errors="coerce").fillna(0).to_numpy(float)   # unknown customer = 0
    return trips, L["base_loss"] + L["per_completed_trip"] * np.minimum(trips, L["trip_cap"])


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    if action == "NO_ACTION": return np.zeros(len(p))
    return np.asarray(p, float) * EFF[action] * np.asarray(loss, float) - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    out = no_action(req, p, loss)
    out[order(p, req.trip_id)[:capacity(len(req))]] = "CONTACT_CUSTOMER"
    return out


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none).
    Returns (actions, score) where score = EIB - lam * cost of the chosen action (0 for NO_ACTION)."""
    n = len(req); act = np.array(["NO_ACTION"] * n, dtype=object); score = np.zeros(n)
    for a in ["CONTACT_CUSTOMER", "REASSIGN_DRIVER", "OFFER_INCENTIVE"]:
        b = eib(p, loss, a)
        s = np.where(eligible(req, a) & (b > 0), b - lam * COST[a], -np.inf)
        better = s > score
        act = np.where(better, a, act); score = np.where(better, s, score)
    return act, score


def _fill(req, act, score):
    """Take requests in published order (score desc, trip_id asc) until capacity is full; skip a request whose action no longer fits the budget."""
    out = no_action(req, None, None); cap = capacity(len(req)); left = budget(len(req)); taken = 0
    for i in order(score, req.trip_id):
        if taken >= cap: break
        if score[i] <= 0: break
        c = COST[act[i]]
        if c > left: continue                      # skip, no downgrade
        out[i] = act[i]; left -= c; taken += 1
    return out


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB until capacity; skip what no longer fits the budget."""
    act, score = best_action(req, p, loss, lam=0.0)
    return _fill(req, act, score)


LAM = 0.2    # price per EGP of budget, chosen on the time-ordered validation split (train on trips, decide on recent_labelled)


def proposed(req, p, loss):
    """YOUR policy: like cost_aware but every EGP of cost is charged a shadow price LAM, so cheaper actions win when the gain is similar."""
    act, score = best_action(req, p, loss, lam=LAM)
    return _fill(req, act, score)


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()
