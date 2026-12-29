"""Demo: who should decide each flagged bank application?   Run with:  streamlit run app.py"""
from pathlib import Path
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import assignment as fair

st.set_page_config(page_title="Fair fraud review", layout="wide")


@st.cache_data
def get_data():
    return fair.load(Path(__file__).parent / "demo_data.npz")


@st.cache_data(show_spinner="Assigning 4,457 cases...")
def assign(team, share, allowed):
    """allowed = share of the original age gap that may remain (1.0 = no fairness limit)."""
    data, team = get_data(), list(team)
    free, planned, cap = fair.solve(data, team, share=share)
    if allowed >= 1:
        return free, planned, planned, cap
    choice, now, cap = fair.solve(data, team, limit=abs(planned) * allowed, share=share)
    return choice, planned, now, cap


data = get_data()
st.title("Who should decide each flagged application?")
st.write("Each of the 4,457 applications flagged in month 8 goes to the model or to one analyst. "
         "The assignment keeps the expected cost low, respects the workload of every analyst and limits the age gap.")

with st.sidebar:
    st.header("Settings")
    number = st.selectbox("Team of 10 analysts", range(1, 13), format_func=lambda i: f"Team {i}")
    share = st.slider("Cases reviewed by analysts (%)", 10, 100, 70, 10) / 100
    allowed = st.slider("Age gap allowed (% of the gap without a limit)", 0, 100, 50, 10) / 100
    st.caption("100% means no fairness limit. The applications and the analysts are simulated.")

team = [int(a) for a in data["teams"][number - 1]]
choice, before, planned, cap = assign(tuple(team), share, allowed)
names = [f"Analyst {a}" for a in team] + ["Model: accept", "Model: reject"]
reject = fair.decide(data, team, choice)
ours, model = fair.evaluate(data, reject), fair.evaluate(data, fair.model_only(data))

a, b, c = st.columns(3)
a.metric("Cost per 100 flagged cases", f"{ours['cost']:.2f}", f"{ours['cost'] - model['cost']:+.2f} vs model only", delta_color="inverse")
b.metric("Fraud caught", f"{ours['fraud_caught']:.1f}%", f"{ours['fraud_caught'] - model['fraud_caught']:+.1f} points vs model only")
c.metric("Age gap (points)", f"{ours['gap']:.2f}", f"{ours['gap'] - model['gap']:+.2f} vs model only", delta_color="inverse")
st.caption("Cost: 1 for a missed fraud, 0.057 for a wrongful rejection. Age gap: wrongful rejection rate of genuine applicants "
           "aged 50 and over minus the rate of those under 50, over all genuine applicants of the month.")

left, right = st.columns(2)
with left:
    st.subheader("Genuine applicants wrongly rejected")
    rates = pd.DataFrame({"Method": ["Model only"] * 2 + ["This assignment"] * 2, "Age": ["Under 50", "50 and over"] * 2,
                          "Rate (%)": [model["under_50"], model["over_50"], ours["under_50"], ours["over_50"]]})
    base = alt.Chart(rates).encode(y=alt.Y("Age:N", sort=["Under 50", "50 and over"], title=None),
                                   yOffset=alt.YOffset("Method:N", sort=["Model only", "This assignment"]), x=alt.X("Rate (%):Q"))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color("Method:N", scale=alt.Scale(
        domain=["Model only", "This assignment"], range=["#9aa1ab", "#247ce0"]), legend=alt.Legend(orient="bottom", title=None)))
    st.altair_chart(bars + base.mark_text(align="left", dx=4).encode(text=alt.Text("Rate (%):Q", format=".2f")), width="stretch")
with right:
    st.subheader("Cases per decision-maker")
    used = np.bincount(choice, minlength=len(names))
    st.dataframe(pd.DataFrame({"Decision-maker": names, "Cases": used, "Limit": [str(cap)] * len(team) + ["none"] * 2}),
                 hide_index=True, width="stretch", height=300)

st.subheader("Look at one case")
i = int(st.number_input("Case number", 0, len(choice) - 1, 0))
wrongful, missed, cost = fair.options(data, team)
older = "50 and over" if data["older"][i] else "under 50"
st.write(f"Applicant **{older}**, requested credit limit **{data['credit_limit'][i]:.0f}**, "
         f"fraud probability **{100 * data['p'][i]:.1f}%**. Assigned to: **{names[choice[i]]}**.")
table = pd.DataFrame({"Decision-maker": names, "Wrongful rejection (%)": 100 * wrongful[i], "Missed fraud (%)": 100 * missed[i],
                      "Expected cost x 100": 100 * cost[i]}).sort_values("Expected cost x 100")
st.dataframe(table.round(2), hide_index=True, width="stretch")
st.caption("The cheapest option is not always chosen: the best analyst may be full, or the case may be needed to keep the age gap within the limit.")
