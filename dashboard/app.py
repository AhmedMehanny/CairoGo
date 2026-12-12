"""Local CairoGo operations dashboard. Run: streamlit run dashboard/app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def money(value: float) -> str:
    return f"{value:,.0f} EGP"


st.set_page_config(page_title="CairoGo Operations", page_icon="🚕", layout="wide")

required_files = [
    ROOT / "results.json",
    ROOT / "decisions.csv",
    ROOT / "holdout_predictions.csv",
    ROOT / "segments.csv",
    ROOT / "dashboard" / "summary.json",
]
missing = [p.name if p.parent == ROOT else str(p.relative_to(ROOT)) for p in required_files if not p.is_file()]
if missing:
    st.error("Required dashboard inputs are missing: " + ", ".join(missing))
    st.stop()

results = read_json(ROOT / "results.json")
summary = read_json(ROOT / "dashboard" / "summary.json")
decisions = pd.read_csv(ROOT / "decisions.csv")
predictions = pd.read_csv(ROOT / "holdout_predictions.csv")
segments = pd.read_csv(ROOT / "segments.csv")

if "p_fail" not in predictions or not {"trip_id", "action", "p_fail", "est_loss", "est_benefit"}.issubset(decisions.columns):
    st.error("The prediction or decision files do not match their required columns.")
    st.stop()

validation = results.get("validation", {})
decision_results = results.get("decision", {})
segment_results = decision_results.get("segments_analysis", {})
segment_table = pd.DataFrame(segment_results.get("segment_table", []))
segment_names = results.get("segment_interpretations", {})

st.title("CairoGo | Operations risk & decisions")
st.caption("Holdout request batch · Actions follow the published policy and constraints")
st.warning("All benefit and loss amounts are simulated estimates under the published assumptions, not observed profit.", icon="⚠️")

# These four measures make the capacity, budget, and simulated value visible immediately.
kpis = st.columns(4)
kpis[0].metric("Requests", f"{summary.get('n_requests', len(decisions)):,}")
kpis[1].metric("Actions / 15% capacity", f"{summary.get('n_actions', 0):,} / {summary.get('capacity', 0):,}")
kpis[2].metric("Budget used", f"{money(summary.get('total_cost', 0))} / {money(summary.get('budget', 0))}")
kpis[3].metric("Estimated benefit · simulated", money(summary.get("est_benefit_total", 0)))

left, right = st.columns([0.85, 1.5], gap="large")
with left:
    st.subheader("Request risk")
    p = pd.to_numeric(predictions["p_fail"], errors="coerce").dropna()
    risk_metrics = st.columns(2)
    risk_metrics[0].metric("Average failure risk", f"{p.mean():.1%}" if len(p) else "—")
    risk_metrics[1].metric("High risk (>= 50%)", f"{int((p >= 0.5).sum()):,}")
    risk_bins = pd.cut(p, bins=[-0.001, .1, .2, .3, .5, 1.001],
                       labels=["0-10%", "10-20%", "20-30%", "30-50%", "50%+"])
    counts = risk_bins.value_counts(sort=False).rename_axis("Failure-risk band").to_frame("Requests")
    st.bar_chart(counts, height=180)

with right:
    st.subheader("Validation model comparison")
    model_rows = []
    for model, metrics in validation.items():
        if isinstance(metrics, dict) and "auc" in metrics:
            model_rows.append({
                "Model": model,
                "AUC": metrics.get("auc"),
                "Recall at top 15%": metrics.get("recall_at_15"),
                "Brier score": metrics.get("brier"),
            })
    if model_rows:
        model_frame = pd.DataFrame(model_rows).sort_values("AUC", ascending=False)
        st.dataframe(
            model_frame.style.format({"AUC": "{:.3f}", "Recall at top 15%": "{:.1%}", "Brier score": "{:.3f}"}, na_rep="—"),
            hide_index=True, width="stretch", height=210,
        )
        best = model_frame.iloc[0]
        st.caption(f"Highest validation AUC: **{best['Model']}** ({best['AUC']:.3f}).")
    else:
        st.info("Model comparison metrics are not available in results.json.")

st.divider()
priority_col, policy_col, segment_col = st.columns([1.2, 0.9, 1.2], gap="medium")

with priority_col:
    st.subheader("Prioritized requests & actions")
    acted = decisions.loc[decisions["action"] != "NO_ACTION"].copy()
    acted["p_fail"] = pd.to_numeric(acted["p_fail"], errors="coerce")
    acted["est_benefit"] = pd.to_numeric(acted["est_benefit"], errors="coerce")
    top = acted.sort_values(["est_benefit", "p_fail"], ascending=False).head(10)
    top = top[["trip_id", "action", "p_fail", "est_benefit"]].rename(columns={
        "trip_id": "Request", "action": "Recommended action",
        "p_fail": "Failure risk", "est_benefit": "Est. benefit (EGP)",
    })
    st.dataframe(
        top.style.format({"Failure risk": "{:.1%}", "Est. benefit (EGP)": "{:,.2f}"}, na_rep="—"),
        hide_index=True, width="stretch", height=300,
    )

with policy_col:
    st.subheader("Action mix & policy value")
    actions = summary.get("actions_by_type", {})
    if actions:
        st.bar_chart(pd.Series(actions, name="Requests"), height=175)
    benefits = (decision_results.get("public_holdout", {}) or {}).get("est_benefit", {})
    if benefits:
        benefit_frame = pd.DataFrame([
            {"Policy": name.replace("_", " ").title(), "Estimated benefit (EGP)": value}
            for name, value in benefits.items()
        ])
        st.dataframe(
            benefit_frame.style.format({"Estimated benefit (EGP)": "{:,.2f}"}),
            hide_index=True, width="stretch", height=190,
        )

with segment_col:
    st.subheader("Customer groups & recommendation")
    if not segment_table.empty:
        segment_table["Group"] = segment_table["cluster"].map(
            lambda c: "Unassigned" if str(c) == "-1" else f"Group {c}"
        )
        segment_table["Profile"] = segment_table["cluster"].map(
            lambda c: segment_names.get(str(c), "Profile not available")
        )
        segment_table["Action rate"] = segment_table["share_actioned"].map(lambda x: f"{x:.1%}")
        segment_table = segment_table.rename(columns={
            "n_requests": "Requests", "mean_est_loss": "Mean est. loss (EGP)"
        })
        st.dataframe(
            segment_table[["Group", "Requests", "Mean est. loss (EGP)", "Action rate", "Profile"]],
            hide_index=True, width="stretch", height=220,
        )
    else:
        st.info("Segment analysis is not available in results.json.")

    claim = segment_results.get("claim", "")
    difference = float(segment_results.get("difference", 0) or 0)
    if claim == "no_difference":
        recommendation = (
            "Keep the proposed policy as the operating default. Validation found no clear measurable "
            f"benefit from segment adjustments (simulated difference {difference:+,.2f} EGP). "
            "Use customer groups for monitoring and revisit targeting when more evidence is available."
        )
    elif difference > 0:
        recommendation = (
            f"The segment-informed policy showed a positive simulated validation difference of {difference:,.2f} EGP. "
            "Pilot segment adjustments with budget and capacity monitoring before wider use."
        )
    else:
        recommendation = (
            f"The segment-informed policy showed a negative simulated validation difference of {difference:,.2f} EGP. "
            "Keep the segment-free policy and monitor group outcomes."
        )
    st.info(recommendation)

st.caption("Decision counts and costs come from decisions.csv and policy.py --summary. Model metrics are from the time-based validation results.")
