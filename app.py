"""Interactive counterparty-risk & CVA app.

Run locally:   streamlit run app.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from app_engine import Inputs, run, incremental_cva, HAVE_CPP

st.set_page_config(page_title="CVA Engine | Hanniel Kouamé", page_icon="📉", layout="wide")

RED, BLUE, GREEN, GREY, ORANGE = "#D62839", "#1F6FB2", "#2E9E5B", "#8C8C8C", "#E8871E"
GITHUB = "https://github.com/hannielkouame/cva-engine"

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
div[data-testid="stMetric"] {background: rgba(127,127,127,0.07); border-radius: 10px; padding: 10px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem;}
</style>""", unsafe_allow_html=True)

st.title("Counterparty Credit Risk & CVA Engine")
st.caption(f"Hull-White rates · netted swap exposure · CDS-implied default · collateral · wrong-way risk  —  "
           f"by **Hanniel Kouamé** · [code and validation report]({GITHUB})")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Market")
    curve_shift = st.slider("Parallel shift of today's curve (bp)", -200, 200, 0, 25)
    sigma_bp = st.slider("Rate volatility σ (bp per year)", 40, 200, 100, 10,
                         help="Hull-White short-rate volatility. 100 bp = rates move about ±1% a year.")
    a = st.slider("Mean reversion a", 0.01, 0.15, 0.03, 0.01)

    st.header("Counterparty")
    cds5 = st.slider("5Y CDS spread (bp)", 20, 600, 140, 10,
                     help="The whole CDS curve (1Y-30Y) is scaled with this 5Y quote.")
    recovery = st.slider("Recovery rate", 0.0, 0.8, 0.40, 0.05)
    beta = st.slider("Wrong-way risk β", -100, 100, 0, 25,
                     help="+100 bp in rates multiplies the counterparty's hazard by e^(β/100). "
                          "The CDS curve is still repriced exactly.")
    own_cds = st.slider("Bank's own CDS (bp, for DVA)", 10, 300, 60, 10)

    st.header("Collateral (CSA)")
    csa = st.toggle("Two-way CSA", value=False)
    threshold = st.number_input("Threshold ($)", 0, 50_000_000, 0, 250_000, disabled=not csa)
    mta = st.number_input("Minimum transfer amount ($)", 0, 5_000_000, 100_000, 50_000, disabled=not csa)
    mpor = st.slider("Margin period of risk (business days)", 2, 40, 10, 1, disabled=not csa)

    st.header("Simulation")
    n_paths = st.select_slider("Monte Carlo paths", [2_000, 5_000, 10_000, 20_000, 50_000], 10_000)

# ---------------- trades ----------------
DEFAULT = pd.DataFrame([
    dict(Trade="10Y payer", **{"Notional ($M)": 10.0, "Side": "Pay fixed", "Start (Y)": 0.0, "Maturity (Y)": 10.0, "Rate vs par (bp)": 0}),
    dict(Trade="5Y receiver", **{"Notional ($M)": 15.0, "Side": "Receive fixed", "Start (Y)": 0.0, "Maturity (Y)": 5.0, "Rate vs par (bp)": 0}),
    dict(Trade="7Y payer", **{"Notional ($M)": 8.0, "Side": "Pay fixed", "Start (Y)": 0.0, "Maturity (Y)": 7.0, "Rate vs par (bp)": 25}),
    dict(Trade="3Y-into-7Y payer", **{"Notional ($M)": 5.0, "Side": "Pay fixed", "Start (Y)": 3.0, "Maturity (Y)": 10.0, "Rate vs par (bp)": 0}),
    dict(Trade="15Y receiver", **{"Notional ($M)": 6.0, "Side": "Receive fixed", "Start (Y)": 0.0, "Maturity (Y)": 15.0, "Rate vs par (bp)": -10}),
])

tab_dash, tab_how, tab_val = st.tabs(["Dashboard", "How it works", "Validation"])

with tab_dash:
    st.subheader("Netting set: swaps with one counterparty")
    st.caption("Edit, add or delete rows. Rates are set relative to today's par swap rate; dates are rounded to quarters.")
    table = st.data_editor(
        DEFAULT, num_rows="dynamic", width="stretch", hide_index=True, key="trades",
        column_config={
            "Side": st.column_config.SelectboxColumn(options=["Pay fixed", "Receive fixed"], required=True),
            "Notional ($M)": st.column_config.NumberColumn(min_value=0.1, max_value=1000.0, step=0.5),
            "Start (Y)": st.column_config.NumberColumn(min_value=0.0, max_value=25.0, step=0.25),
            "Maturity (Y)": st.column_config.NumberColumn(min_value=0.25, max_value=30.0, step=0.25),
            "Rate vs par (bp)": st.column_config.NumberColumn(min_value=-500, max_value=500, step=5),
        })
    rows = table.dropna()
    trades = tuple((str(r["Trade"]), float(r["Notional ($M)"]) * 1e6, r["Side"] == "Pay fixed",
                    float(r["Start (Y)"]), float(r["Maturity (Y)"]), float(r["Rate vs par (bp)"]))
                   for _, r in rows.iterrows())

    inp = Inputs(trades=trades, a=a, sigma_bp=sigma_bp, curve_shift_bp=curve_shift, cds5_bp=cds5,
                 recovery=recovery, own_cds_bp=own_cds, csa=csa, threshold=float(threshold),
                 mta=float(mta), mpor_days=int(mpor), beta=float(beta), n_paths=int(n_paths))

    @st.cache_data(show_spinner=False, max_entries=64)
    def cached_run(inp):
        return run(inp)

    try:
        with st.spinner("Simulating..."):
            r = cached_run(inp)
    except ValueError as e:
        st.warning(str(e)); st.stop()

    def money(v):
        sgn = "-" if v < 0 else ""
        v = abs(v)
        return f"{sgn}${v/1e6:,.2f}M" if v >= 1e6 else f"{sgn}${v:,.0f}"

    c = st.columns(5)
    c[0].metric("Portfolio value (risk-free)", money(r["value_today"]))
    c[1].metric("CVA", money(r["CVA"]),
                delta=(f"{r['CVA']/r['CVA_nocsa']-1:+.0%} vs no CSA" if csa and r["CVA_nocsa"] > 0 else None),
                delta_color="inverse")
    c[2].metric("DVA", money(r["DVA"]))
    c[3].metric("Bilateral CVA", money(r["BCVA"]))
    c[4].metric("Peak PFE 95%", money(r["PFE"].max()))
    extra = []
    if beta != 0:
        extra.append(f"wrong-way β = {beta:+d} changes CVA by {r['CVA']/r['CVA_independent']-1:+.0%} vs independence")
    extra.append(f"CVA ≈ {r['CVA_bp']:.1f} bp/yr running on total notional")
    extra.append(f"{n_paths:,} paths · {r['engine']} engine · {r['seconds']:.1f} s")
    st.caption(" · ".join(extra))

    t = r["times"]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=r["PFE"] / 1e6, name="PFE 95%", line=dict(color=BLUE, width=2),
                                 fill="tozeroy", fillcolor="rgba(31,111,178,0.10)"))
        if csa:
            fig.add_trace(go.Scatter(x=t, y=r["EE_nocsa"] / 1e6, name="EE without CSA",
                                     line=dict(color=GREY, width=2, dash="dash")))
        fig.add_trace(go.Scatter(x=t, y=r["EE"] / 1e6, name="Expected exposure (EE)", line=dict(color=RED, width=3)))
        fig.add_trace(go.Scatter(x=t, y=r["ENE"] / 1e6, name="Expected negative exposure", line=dict(color=GREEN, width=2)))
        fig.update_layout(title="Exposure profile", xaxis_title="Years", yaxis_title="$ millions",
                          height=400, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with right:
        yrs = np.arange(int(np.ceil(t[-1])))
        by_year = [r["contrib"][(t[1:] > y) & (t[1:] <= y + 1 + 1e-9)].sum() for y in yrs]
        fig = go.Figure(go.Bar(x=yrs + 0.5, y=np.array(by_year) / 1e3, marker_color=RED,
                               hovertemplate="Year %{x:.0f}: $%{y:.1f}k<extra></extra>"))
        fig.update_layout(title="Where the CVA comes from", xaxis_title="Year", yaxis_title="$ thousands",
                          height=400, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        q = r["fan"] / 1e6
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=q[4], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t, y=q[0], fill="tonexty", fillcolor="rgba(31,111,178,0.15)", line=dict(width=0), name="5-95%"))
        fig.add_trace(go.Scatter(x=t, y=q[3], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=t, y=q[1], fill="tonexty", fillcolor="rgba(31,111,178,0.35)", line=dict(width=0), name="25-75%"))
        fig.add_trace(go.Scatter(x=t, y=q[2], line=dict(color=BLUE, width=2), name="Median"))
        fig.add_hline(y=0, line_color="black", line_width=1)
        fig.update_layout(title="Simulated portfolio value", xaxis_title="Years", yaxis_title="$ millions",
                          height=360, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure(go.Scatter(x=r["pd_times"], y=100 * r["pd"], line=dict(color=RED, width=3), name="Default probability"))
        fig.update_layout(title=f"Counterparty default probability (5Y CDS {cds5} bp)", xaxis_title="Years",
                          yaxis_title="Cumulative %", height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("What does each trade cost?")
    st.caption("Stand-alone CVA vs incremental CVA (the CVA a trade adds given the rest of the book, same random numbers).")
    if st.button("Compute incremental CVA", type="primary"):
        with st.spinner("Running the portfolio with and without each trade..."):
            full, inc = incremental_cva(inp)
        df = pd.DataFrame([(n, a_, i_) for n, a_, i_ in inc], columns=["Trade", "Stand-alone CVA", "Incremental CVA"])
        fig = go.Figure()
        fig.add_trace(go.Bar(y=df["Trade"], x=df["Stand-alone CVA"] / 1e3, orientation="h", name="Stand-alone", marker_color=GREY))
        fig.add_trace(go.Bar(y=df["Trade"], x=df["Incremental CVA"] / 1e3, orientation="h", name="Incremental",
                             marker_color=[RED if v > 0 else GREEN for v in df["Incremental CVA"]]))
        fig.update_layout(barmode="group", xaxis_title="$ thousands", height=320, yaxis=dict(autorange="reversed"),
                          margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Sum of stand-alone CVAs ${df['Stand-alone CVA'].sum():,.0f} vs portfolio CVA ${full:,.0f}: "
                   "netting means trades that offset the book have negative incremental CVA.")

with tab_how:
    st.markdown("""
### What the app computes
**CVA** is the price of the risk that a counterparty defaults while it owes the bank money:

> CVA = (1 − Recovery) × Σ  E[discounted positive exposure at t] × P(default between t and t + Δt)

**1. Interest rates.** A one-factor **Hull-White** model, fitted exactly to today's yield curve, is simulated *exactly*
(joint Gaussian steps for the short rate and its integral, no discretisation error).

**2. Exposure.** Every swap is revalued on every path and date with the closed-form Hull-White bond price.
Values are **netted** across the counterparty's trades (ISDA netting). EE = average positive value; PFE 95% = 95th percentile.

**3. Default probabilities.** A piecewise-constant hazard rate is **bootstrapped** from the counterparty's CDS curve,
so every CDS quote is repriced exactly.

**4. Collateral.** A two-way CSA with threshold and minimum transfer amount. Collateral is called on the portfolio value
one **margin period of risk** before default, which is why exposure never goes to zero.
Exposure is read one month after each payment date to avoid the cash-flow spikes of the classical model.

**5. Wrong-way risk.** The hazard rate on each path is multiplied by e^(β·x(t)), where x is the rate state, and recalibrated
so the CDS curve is still repriced. β > 0: the counterparty gets riskier when rates rise.

**6. DVA** uses the bank's own CDS and the expected negative exposure. Bilateral CVA = CVA − DVA
(independent defaults, first-to-default ignored).

### Limitations
One-factor rates (no curve twists), single currency and single curve, Gaussian rates can go negative,
classical collateral model, no initial margin, simple parametric wrong-way risk.
""")

with tab_val:
    st.markdown("""
### Every component is checked against an independent answer
| Check | Result |
|---|---|
| Monte Carlo reprices today's curve (1Y-30Y) | errors < 1 bp, inside Monte Carlo noise |
| Independent Euler scheme vs exact simulation | z = 1.0 |
| Swap martingale test | z < 0.6 at every date |
| Simulated positive exposure vs **Jamshidian swaption formula** | < 0.35% at every date and strike |
| C++ engine vs Python reference | identical to 10⁻⁸ $ |
| Single-swap CVA: simulation vs semi-analytic swaption strip | 0.11% |
| CDS bootstrap repricing | exact (< 10⁻⁹) |
| Collateral: 20-day vs 10-day margin period | exposure ratio 1.42 ≈ √2 as theory predicts |
| Wrong-way model reprices CDS for every β | error < 10⁻¹¹ |
| Neural network vs Longstaff-Schwartz regression for future values | equal CVA (−1.0% both); polynomial slightly better in this 1-factor model |

36 automated tests. Full write-up in the validation report on GitHub.
""")
