"""Day 4 - CVA, DVA and collateral.

  K1  Bootstrap default probabilities from the counterparty's CDS curve; check repricing
  K2  Single-swap CVA: simulation engine vs semi-analytic swaption strip
  K3  Portfolio CVA, DVA, bilateral CVA, CS01
  K4  Incremental CVA of each trade (what a new trade costs given netting)
  K5  Collateral (CSA): threshold, minimum transfer amount, margin period of risk
Figures: d4_credit_and_cva.png, d4_collateral.png, d4_incremental.png
"""
import sys, time, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from curve import demo_curve
from hull_white import HullWhite
from portfolio import demo_portfolio, engine_trades
from swap import Swap
from swaption import swaption_jamshidian
from credit import bootstrap, cds_par_spread
from xva import cva, dva, cva_contributions, collateralised_exposure
import cvaengine

A, SIGMA = 0.03, 0.01
curve = demo_curve()
hw = HullWhite(A, SIGMA, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
TQ = np.round(np.linspace(0.0, 15.0, 61), 10)
trades = demo_portfolio(curve)
M = 1e6

# counterparty: BBB-type corporate; bank: A-type
CDS_T = np.array([1, 3, 5, 7, 10, 15.0])
CDS_S = np.array([80, 110, 140, 155, 170, 180]) * 1e-4
R_CP, R_OWN, OWN_SPREAD = 0.40, 0.40, 0.0060

lines = ["# Day 4 - CVA, DVA and collateral", ""]
out = {}

# ---------- K1 ----------
hz = bootstrap(curve, CDS_T, CDS_S, R_CP)
hz_own = bootstrap(curve, [15.0], [OWN_SPREAD], R_OWN)
lines += ["## K1 - Counterparty CDS bootstrap (recovery 40%)", "",
          "| maturity | quote (bp) | repriced (bp) | hazard on piece | credit triangle s/(1-R) | cumulative PD |",
          "|---|---|---|---|---|---|"]
errs = []
for T, s, l in zip(CDS_T, CDS_S, hz.lam):
    rep = cds_par_spread(curve, hz, T, R_CP)
    errs.append(abs(rep - s) * 1e4)
    lines.append(f"| {T:g}Y | {s*1e4:.0f} | {rep*1e4:.4f} | {l:.4%} | {s/(1-R_CP):.4%} | {1-hz.survival(T):.2%} |")
out["K1_max_reprice_err_bp"] = float(max(errs))

# ---------- K2 ----------
par10 = Swap(1, 0, 10).par_rate(curve)
single = cvaengine.Engine(A, SIGMA, NSS, TQ.tolist(),
                          [dict(notional=1e7, fixed_rate=par10, maturity=10.0, payer=True, start=0.0)])
rs = single.run(400_000, 11, 0.95, False)
strip = np.zeros_like(TQ)
for k, t in enumerate(TQ):
    if t <= 0 or t >= 10 - 1e-9:
        continue
    rem = np.arange(0.5, 10.01, 0.5); rem = rem[rem > t + 1e-9]
    strip[k] = swaption_jamshidian(hw, t, rem, par10, notional=1e7, taus=np.full(len(rem), 0.5))
strip[0] = 0.0
cva_mc, cva_an = cva(TQ, rs["dEE"], hz, R_CP), cva(TQ, strip, hz, R_CP)
lines += ["", "## K2 - Single 10Y payer swap ($10M): CVA two ways", "",
          f"- Simulation engine (400k paths): ${cva_mc:,.0f}",
          f"- Semi-analytic swaption strip (Jamshidian at every quarter): ${cva_an:,.0f}",
          f"- Relative difference: {cva_mc/cva_an-1:+.3%}",
          f"- As a running spread on the swap: {1e4*cva_an/(1e7*Swap(1,0,10).annuity0(curve)):.1f} bp per year"]
out.update(K2_cva_mc=cva_mc, K2_cva_analytic=cva_an)

# ---------- simulate once on a grid that also holds the margin-call dates ----------
# Exposure under collateral is read one month after each quarterly payment date,
# so no swap cash flow falls inside the margin period (see "cash-flow spikes" below).
MPOR10, MPOR20 = 10 / 252, 20 / 252
TE = np.round(np.concatenate([[0.0], TQ[:-1] + 1 / 12]), 10)
lag10 = TE[1:] - MPOR10; lag20 = TE[1:] - MPOR20
G = np.unique(np.round(np.concatenate([TQ, TE, lag10, lag20]), 10))
iq = np.searchsorted(G, TQ); ie = np.searchsorted(G, TE)
il10 = np.concatenate([[ie[0]], np.searchsorted(G, np.round(lag10, 10))])
il20 = np.concatenate([[ie[0]], np.searchsorted(G, np.round(lag20, 10))])
# same idea on the payment dates themselves (to show the spikes)
lagq = np.searchsorted(G, np.round(TQ[1:] - MPOR10, 10))
engG = cvaengine.Engine(A, SIGMA, NSS, np.unique(np.concatenate([G, np.round(TQ[1:] - MPOR10, 10)])).tolist(),
                        engine_trades(trades))
G = np.unique(np.concatenate([G, np.round(TQ[1:] - MPOR10, 10)]))
iq = np.searchsorted(G, TQ); ie = np.searchsorted(G, TE)
il10 = np.concatenate([[ie[0]], np.searchsorted(G, np.round(lag10, 10))])
il20 = np.concatenate([[ie[0]], np.searchsorted(G, np.round(lag20, 10))])
ilq = np.concatenate([[iq[0]], np.searchsorted(G, np.round(TQ[1:] - MPOR10, 10))])
N = 60_000
t0 = time.time()
x, D = hw.simulate(G, N, seed=404)
V = engG.value_paths(x)
t_sim = time.time() - t0
Vq, Dq = V[:, iq], D[:, iq]
Ve, De = V[:, ie], D[:, ie]

# ---------- K3 ----------
pos, neg = np.maximum(Vq, 0), np.minimum(Vq, 0)
dEE, dENE = (Dq * pos).mean(0), (Dq * neg).mean(0)
CVA = cva(TQ, dEE, hz, R_CP)
DVA = dva(TQ, dENE, hz_own, R_OWN)
hz_up = bootstrap(curve, CDS_T, CDS_S + 1e-4, R_CP)
CS01 = cva(TQ, dEE, hz_up, R_CP) - CVA
lines += ["", f"## K3 - Portfolio CVA ({N:,} paths on {len(G)} dates, {t_sim:.1f} s)", "",
          f"- Portfolio value today (risk-free): ${Vq[:,0].mean():,.0f}",
          f"- CVA (counterparty default): ${CVA:,.0f}",
          f"- DVA (bank's own default, CDS {OWN_SPREAD*1e4:.0f} bp): ${DVA:,.0f}",
          f"- Bilateral CVA = CVA - DVA: ${CVA-DVA:,.0f}",
          f"- CS01 (CVA change for +1 bp on every CDS quote): ${CS01:,.0f}",
          f"- Risky value of the portfolio = ${Vq[:,0].mean():,.0f} - ${CVA:,.0f} + ${DVA:,.0f} = ${Vq[:,0].mean()-CVA+DVA:,.0f}"]
out.update(CVA=CVA, DVA=DVA, BCVA=CVA - DVA, CS01=CS01)

# ---------- K4 incremental CVA (common random numbers) ----------
NI = 200_000
full = cvaengine.Engine(A, SIGMA, NSS, TQ.tolist(), engine_trades(trades)).run(NI, 77, 0.95, False)
cva_full = cva(TQ, full["dEE"], hz, R_CP)
inc, alone = [], []
for i, t in enumerate(trades):
    rest = [tr for j, tr in enumerate(trades) if j != i]
    r_wo = cvaengine.Engine(A, SIGMA, NSS, TQ.tolist(), engine_trades(rest)).run(NI, 77, 0.95, False)
    r_al = cvaengine.Engine(A, SIGMA, NSS, TQ.tolist(), engine_trades([t])).run(NI, 77, 0.95, False)
    inc.append(cva_full - cva(TQ, r_wo["dEE"], hz, R_CP))
    alone.append(cva(TQ, r_al["dEE"], hz, R_CP))
lines += ["", f"## K4 - Incremental vs stand-alone CVA ({NI:,} paths, same random numbers)", "",
          "| trade | stand-alone CVA | incremental CVA (added last) |", "|---|---|---|"]
for t, a_, i_ in zip(trades, alone, inc):
    lines.append(f"| {t['name']} | ${a_:,.0f} | ${i_:+,.0f} |")
lines += [f"| **Sum** | ${sum(alone):,.0f} | ${sum(inc):+,.0f} |",
          f"| **Portfolio** | | ${cva_full:,.0f} |"]
out.update(cva_standalone_sum=float(sum(alone)), cva_portfolio=float(cva_full))

# ---------- K5 collateral ----------
scen = [
    ("No CSA", None),
    ("Threshold $1M, MTA $100k, MPoR 10d", dict(th=1e6, mta=1e5, lag=il10)),
    ("Threshold $0, MTA $100k, MPoR 10d", dict(th=0.0, mta=1e5, lag=il10)),
    ("Threshold $0, MTA $0, MPoR 10d", dict(th=0.0, mta=0.0, lag=il10)),
    ("Threshold $0, MTA $0, MPoR 20d", dict(th=0.0, mta=0.0, lag=il20)),
]
lines += ["", "## K5 - Collateral (two-way CSA), exposure read 1 month after each payment date", "",
          "| CSA terms | CVA | vs no CSA | peak EE | peak PFE 95% |", "|---|---|---|---|---|"]
prof = {}
for name, p in scen:
    if p is None:
        e = dict(EE=np.maximum(Ve, 0).mean(0), dEE=(De * np.maximum(Ve, 0)).mean(0),
                 PFE=np.maximum(np.quantile(Ve, 0.95, axis=0, method="lower"), 0))
    else:
        e = collateralised_exposure(Ve, V[:, p["lag"]], De, p["th"], p["mta"])
    c = cva(TE, e["dEE"], hz, R_CP)
    prof[name] = (e, c)
    lines.append(f"| {name} | ${c:,.0f} | {c/prof['No CSA'][1]-1:+.0%} | ${e['EE'].max():,.0f} | ${e['PFE'].max():,.0f} |")
out["collateral"] = {n: v[1] for n, v in prof.items()}
sp = collateralised_exposure(Vq, V[:, ilq], Dq, 0.0, 0.0)
cva_sp = cva(TQ, sp["dEE"], hz, R_CP)
lines += ["", "Cash-flow spikes: read ON the payment dates, the same zero-threshold CSA gives "
          f"CVA ${cva_sp:,.0f} and peak EE ${sp['EE'].max():,.0f}. In the classical model both parties keep "
          "paying trade flows during the margin period while collateral still reflects the pre-payment value, "
          "so EE spikes on dates where the bank pays net. Refined models (Andersen-Pykhtin-Sokol) treat this explicitly."]
out["cva_zero_threshold_on_payment_dates"] = cva_sp

(ROOT / "results" / "day4_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day4_results.json").write_text(json.dumps(out, indent=2, default=float))
print("\n".join(lines))

# ---------- figures ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
tt = np.linspace(0, 15, 301)
axs[0].plot(tt, 100 * (1 - hz.survival(tt)), lw=2, color="C3", label="Counterparty (CDS 80-180 bp)")
axs[0].plot(tt, 100 * (1 - hz_own.survival(tt)), lw=2, color="C0", label=f"Bank (CDS {OWN_SPREAD*1e4:.0f} bp)")
axs[0].set_xlabel("Years"); axs[0].set_ylabel("Cumulative default probability (%)")
axs[0].set_title("Default probabilities implied by CDS"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
contrib = cva_contributions(TQ, dEE, hz, R_CP)
yrs = np.arange(15)
by_year = [contrib[(TQ[1:] > y) & (TQ[1:] <= y + 1 + 1e-9)].sum() for y in yrs]
axs[1].bar(yrs + 0.5, np.array(by_year) / 1e3, width=0.8, color="crimson", alpha=0.8)
axs[1].set_xlabel("Year"); axs[1].set_ylabel("CVA contribution ($ thousands)")
axs[1].set_title(f"Where the CVA comes from (total ${CVA/1e3:,.0f}k)"); axs[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d4_credit_and_cva.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
styles = {"No CSA": ("grey", "-"), "Threshold $1M, MTA $100k, MPoR 10d": ("C1", "-"),
          "Threshold $0, MTA $0, MPoR 10d": ("C2", "-"), "Threshold $0, MTA $0, MPoR 20d": ("C0", "--")}
for name, (col, ls) in styles.items():
    e, c = prof[name]
    ax.plot(TE, e["EE"] / 1e3, color=col, ls=ls, lw=2, label=f"{name}  (CVA ${c/1e3:,.1f}k)")
ax.set_xlabel("Time (years)"); ax.set_ylabel("Expected exposure ($ thousands)")
ax.set_title("Collateral shrinks exposure; the margin period of risk sets the floor")
ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d4_collateral.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
names = [t["name"] for t in trades]
yy = np.arange(len(names))
ax.barh(yy + 0.2, np.array(alone) / 1e3, height=0.4, color="grey", label="Stand-alone CVA")
ax.barh(yy - 0.2, np.array(inc) / 1e3, height=0.4, color=["crimson" if v > 0 else "C2" for v in inc],
        label="Incremental CVA (given the other 4 trades)")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_xlabel("$ thousands"); ax.set_title("A trade can REDUCE CVA when it offsets the rest of the book")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3, axis="x")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d4_incremental.png", dpi=160); plt.close(fig)
print("figures written")
