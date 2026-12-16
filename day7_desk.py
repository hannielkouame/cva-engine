"""Day 7 - Desk-level extensions: CVA Greeks, CVA hedging, full XVA stack, SA-CCR.

  G   CVA sensitivities: key-rate deltas, CS01 by CDS tenor, vega (central bumps, common random numbers)
  R   Why common random numbers matter for Greeks (links to Project 1)
  H   Hedge: 5 swaps + 1 swaption + 1 CDS neutralise every Greek; tested on large market shocks
  X   XVA stack: CVA, DVA, FVA (FCA/FBA), KVA; SA-CCR vs internal-model EAD; BA-CVA capital
  Q   Quote: how many bp to add to a new 10Y swap's fixed rate to pay for its XVA
Figures: d7_greeks.png, d7_hedge.png, d7_xva.png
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
from portfolio import demo_portfolio, to_swaps
from swap import Swap
from swaption import swaption_jamshidian
from credit import bootstrap
from xva import cva, dva
from sensitivities import CVAPricer, BumpedCurve, KEY_TENORS, parallel, key_rate, cds_value
from regcap import sa_ccr_ead, sa_ccr_addon, ba_cva_capital, effective_maturity, fva, kva, ALPHA

A, SIG = 0.03, 0.01
base = demo_curve()
TQ = np.round(np.linspace(0.0, 15.0, 61), 10)
trades = demo_portfolio(base)
swaps = to_swaps(trades)
CDS_T = np.array([1, 3, 5, 7, 10, 15.0])
CDS_S = np.array([80, 110, 140, 155, 170, 180]) * 1e-4
R = 0.4
N = 40_000
pricer = CVAPricer(swaps, A, TQ, N, seed=2027, cds_tenors=CDS_T, recovery=R)
lines = ["# Day 7 - CVA Greeks, hedging and the full XVA stack", ""]
out = {}
t_all = time.time()

# ================= G: Greeks =================
dEE0, dENE0 = pricer.profile(base, SIG)
cva0 = pricer.cva(base, SIG, CDS_S, dEE0)
kr = []
for j in range(len(KEY_TENORS)):
    up = pricer.cva(key_rate(base, j, +1), SIG, CDS_S)
    dn = pricer.cva(key_rate(base, j, -1), SIG, CDS_S)
    kr.append((up - dn) / 2)
kr = np.array(kr)
par_d = (pricer.cva(parallel(base, +1), SIG, CDS_S) - pricer.cva(parallel(base, -1), SIG, CDS_S)) / 2
cs01 = []
for j in range(len(CDS_T)):
    bump = np.zeros(len(CDS_T)); bump[j] = 1e-4
    cs01.append((pricer.cva(base, SIG, CDS_S + bump, dEE0) - pricer.cva(base, SIG, CDS_S - bump, dEE0)) / 2)
cs01 = np.array(cs01)
cs01_par = (pricer.cva(base, SIG, CDS_S + 1e-4, dEE0) - pricer.cva(base, SIG, CDS_S - 1e-4, dEE0)) / 2
vega = (pricer.cva(base, SIG + 1e-4, CDS_S) - pricer.cva(base, SIG - 1e-4, CDS_S)) / 2

lines += [f"## G - CVA Greeks ({N:,} paths, central bumps of 1 bp, same random numbers)", "",
          f"Base CVA: ${cva0:,.0f}", "",
          "| key rate | 1Y | 2Y | 5Y | 10Y | 15Y | sum | parallel bump |", "|---|---|---|---|---|---|---|---|",
          "| CVA change per +1 bp | " + " | ".join(f"${v:+,.1f}" for v in kr) + f" | ${kr.sum():+,.1f} | ${par_d:+,.1f} |", "",
          "| CDS tenor | 1Y | 3Y | 5Y | 7Y | 10Y | 15Y | sum | parallel bump |", "|---|---|---|---|---|---|---|---|---|",
          "| CS01 per +1 bp | " + " | ".join(f"${v:+,.1f}" for v in cs01) + f" | ${cs01.sum():+,.1f} | ${cs01_par:+,.1f} |", "",
          f"Vega (CVA change for +1 bp of Hull-White sigma): ${vega:+,.1f}"]
out.update(cva0=cva0, key_rate=kr.tolist(), parallel=par_d, cs01=cs01.tolist(), cs01_parallel=cs01_par, vega=vega)

# ================= R: common random numbers =================
other = CVAPricer(swaps, A, TQ, N, seed=99, cds_tenors=CDS_T, recovery=R)
d_crn = pricer.cva(parallel(base, +1), SIG, CDS_S) - cva0
d_ind = other.cva(parallel(base, +1), SIG, CDS_S) - cva0
se_cva = None
lines += ["", "## R - Why the Greeks use the same random numbers", "",
          f"- Parallel +1 bp delta, same random numbers: ${d_crn:+,.1f}",
          f"- Same bump, bumped run on DIFFERENT random numbers: ${d_ind:+,.1f}",
          "- With independent draws the Monte Carlo noise in CVA (hundreds of $) swamps a 1 bp effect (tens of $); "
          "common random numbers cancel it - the same lesson as bump Greeks in the Malliavin project."]
out.update(delta_crn=d_crn, delta_independent=d_ind)

# ================= H: hedge =================
hw0 = HullWhite(A, SIG, base)
hedge_mats = [1, 2, 5, 10, 15]
par_r = {m: Swap(1, 0, m).par_rate(base) for m in hedge_mats}
K_sw = Swap(1, 0, 10.0, start=5.0).par_rate(base)
sw_dates = np.arange(5.5, 10.01, 0.5)
cds_par = {5.0: CDS_S[2], 10.0: CDS_S[4]}
BUCKET_A = np.array([1, 1, 1, 0, 0, 0.0]) * 1e-4      # 1Y-5Y CDS quotes
BUCKET_B = np.array([0, 0, 0, 1, 1, 1.0]) * 1e-4      # 7Y-15Y CDS quotes


def instrument_values(curve, sigma, quotes):
    """Values of the 7 hedge instruments (unit notionals) in a given market."""
    hw = HullWhite(A, sigma, curve)
    vals = [Swap(1.0, par_r[m], m, payer=True).value0(curve) for m in hedge_mats]
    vals.append(swaption_jamshidian(hw, 5.0, sw_dates, K_sw, payer=True))
    for T, sp in cds_par.items():
        vals.append(cds_value(curve, quotes, CDS_T, T, sp, R)[0])
    return np.array(vals)


names = [f"{m}Y payer swap" for m in hedge_mats] + ["5Yx5Y payer swaption", "5Y CDS protection", "10Y CDS protection"]
v_base = instrument_values(base, SIG, CDS_S)
S = np.zeros((8, 8))      # rows: Greeks (5 key rates, vega, CS01 short, CS01 long); cols: instruments
for j in range(5):
    S[j] = (instrument_values(key_rate(base, j, +1), SIG, CDS_S) - instrument_values(key_rate(base, j, -1), SIG, CDS_S)) / 2
S[5] = (instrument_values(base, SIG + 1e-4, CDS_S) - instrument_values(base, SIG - 1e-4, CDS_S)) / 2
S[6] = (instrument_values(base, SIG, CDS_S + BUCKET_A) - instrument_values(base, SIG, CDS_S - BUCKET_A)) / 2
S[7] = (instrument_values(base, SIG, CDS_S + BUCKET_B) - instrument_values(base, SIG, CDS_S - BUCKET_B)) / 2
target = np.concatenate([kr, [vega, cs01[:3].sum(), cs01[3:].sum()]])   # hedge P&L must offset the CVA change
h = np.linalg.solve(S, target)
lines += ["", "## H - Hedging the CVA", "",
          "Hedge notionals solving  sum_i h_i * Greek_i(instrument) = Greek(CVA)  for 5 key-rate deltas, vega and CS01 (1-5Y and 7-15Y CDS buckets):", "",
          "| instrument | notional |", "|---|---|"]
for n_, v in zip(names, h):
    lines.append(f"| {n_} | ${v/1e6:+,.2f}M |")

scen = [
    ("Rates +50 bp", parallel(base, 50), SIG, CDS_S),
    ("Rates -50 bp", parallel(base, -50), SIG, CDS_S),
    ("Bear steepener (5Y +10, 10-15Y +30 bp)", BumpedCurve(base, KEY_TENORS, np.array([0, 0, 10, 30, 30]) * 1e-4), SIG, CDS_S),
    ("Rate vol 100 -> 120 bp", base, SIG + 0.002, CDS_S),
    ("Counterparty CDS x 1.5", base, SIG, CDS_S * 1.5),
    ("All together", parallel(base, 50), SIG + 0.002, CDS_S * 1.5),
]
lines += ["", "Large-shock test (full revaluation, not Greeks):", "",
          "| scenario | CVA change | unhedged P&L | hedge P&L | hedged P&L | % of risk removed |", "|---|---|---|---|---|---|"]
sc_rows = []
for name, crv, sg, q in scen:
    dcva = pricer.cva(crv, sg, q) - cva0
    hp = float(h @ (instrument_values(crv, sg, q) - v_base))
    hedged = -dcva + hp
    sc_rows.append((name, -dcva, hedged))
    lines.append(f"| {name} | ${dcva:+,.0f} | ${-dcva:+,.0f} | ${hp:+,.0f} | ${hedged:+,.0f} | {1-abs(hedged)/abs(dcva):.0%} |")
    # first-order (Greeks) prediction, to separate convexity from hedge error

out["hedge_notionals"] = dict(zip(names, h.tolist()))
out["scenarios"] = sc_rows

# ================= X: XVA stack =================
OWN_SPREAD, FUND_SPREAD, COC = 0.0060, 0.0050, 0.10
hz = bootstrap(base, CDS_T, CDS_S, R)
hz_own = bootstrap(base, [15.0], [OWN_SPREAD], R)
Scp, Sown = hz.survival(TQ), hz_own.survival(TQ)
x, D = pricer._paths(hw0)
V = sum(s.mtm(hw0, TQ, x) for s in swaps)
EE = np.maximum(V, 0).mean(0)
CVA = cva(TQ, dEE0, hz, R)
DVA = dva(TQ, dENE0, hz_own, R)
FCA, FBA = fva(TQ, dEE0, dENE0, Scp, Sown, FUND_SPREAD)
V0 = sum(s.value0(base) for s in swaps)

# SA-CCR at t = 0, and its expected future path for KVA
sac = sa_ccr_ead(trades, V0)
sac_m = sa_ccr_ead(trades, V0, collateral=V0, margined=True, threshold=0.0, mta=1e5, mpor_days=10, nica=0.0)
m1 = TQ <= 1 + 1e-9
eff = np.maximum.accumulate(EE[m1])
eepe = np.sum(eff[1:] * np.diff(TQ[m1])) / 1.0
ead_imm = ALPHA * eepe
RW_CCR = 0.75                          # BBB-rated corporate, standardised approach
cap0_ccr = 0.08 * RW_CCR * sac["EAD"]
cap0_cva = ba_cva_capital(sac["EAD"], effective_maturity(trades))
capital = np.zeros_like(TQ)
for k, t in enumerate(TQ):
    addon_t, _ = sa_ccr_addon(trades, t)
    ead_t = ALPHA * (EE[k] + addon_t)           # expected replacement cost + add-on
    capital[k] = 0.08 * RW_CCR * ead_t + ba_cva_capital(ead_t, effective_maturity(trades, t))
KVA = kva(TQ, capital, base.P(TQ), Scp, COC)
xva_total = -CVA + DVA - FCA + FBA - KVA
lines += ["", "## X - Full XVA stack (no CSA)", "",
          f"Bank CDS {OWN_SPREAD*1e4:.0f} bp (DVA), funding spread {FUND_SPREAD*1e4:.0f} bp (FVA), "
          f"cost of capital {COC:.0%} (KVA), counterparty risk weight {RW_CCR:.0%} (BBB corporate).", "",
          "| component | $ | meaning |", "|---|---|---|",
          f"| Risk-free value | ${V0:,.0f} | what the swaps are worth with no default and free funding |",
          f"| - CVA | ${-CVA:,.0f} | counterparty may default while owing us |",
          f"| + DVA | ${DVA:,.0f} | we may default while owing them |",
          f"| - FCA | ${-FCA:,.0f} | we borrow to fund positive exposure (no collateral received) |",
          f"| + FBA | ${FBA:,.0f} | negative exposure is a funding benefit |",
          f"| - KVA | ${-KVA:,.0f} | shareholders' return on the capital held over the life |",
          f"| **All-in value** | **${V0 + xva_total:,.0f}** | total XVA = ${xva_total:,.0f} |",
          "", "Capital at t = 0:", "",
          "| measure | value |", "|---|---|",
          f"| SA-CCR EAD, no CSA (add-on ${sac['AddOn']:,.0f}, PFE multiplier {sac['multiplier']:.2f}) | ${sac['EAD']:,.0f} |",
          f"| SA-CCR EAD, with CSA (threshold 0, MTA $100k) | ${sac_m['EAD']:,.0f} |",
          f"| Internal-model EAD = 1.4 x Effective EPE (1Y), no CSA | ${ead_imm:,.0f} |",
          f"| CCR capital (8% x {RW_CCR:.0%} x SA-CCR EAD) | ${cap0_ccr:,.0f} |",
          f"| CVA capital (reduced BA-CVA, RW 3%) | ${cap0_cva:,.0f} |",
          "", f"SA-CCR gives {sac['EAD']/ead_imm:.1f}x the internal-model EAD. The internal model sees that the book starts "
          "out of the money and that exposure builds slowly over the first year; the standardised add-on only sees notionals "
          "and maturities. This gap is why banks seek internal-model approval."]
out.update(V0=V0, CVA=CVA, DVA=DVA, FCA=FCA, FBA=FBA, KVA=KVA, EAD_saccr=sac["EAD"], EAD_saccr_csa=sac_m["EAD"],
           EAD_imm=ead_imm, cap_ccr=cap0_ccr, cap_cva=cap0_cva)

# ================= Q: quote for a new trade =================
par_new = Swap(1, 0, 10).par_rate(base)
new = Swap(10e6, par_new, 10.0, payer=True)
new_tr = dict(name="NEW 10Y payer", notional=10e6, fixed_rate=par_new, maturity=10.0, payer=True)


def xva_of(swap_list, trade_list):
    p = CVAPricer(swap_list, A, TQ, N, seed=2027, cds_tenors=CDS_T, recovery=R)
    e, n = p.profile(base, SIG)
    xx, DD = p._paths(hw0)
    VV = sum(s.mtm(hw0, TQ, xx) for s in swap_list)
    EEv = np.maximum(VV, 0).mean(0)
    c = cva(TQ, e, hz, R); f1, _ = fva(TQ, e, n, Scp, Sown, FUND_SPREAD)
    cap = np.array([0.08 * RW_CCR * ALPHA * (EEv[k] + sa_ccr_addon(trade_list, t)[0])
                    + ba_cva_capital(ALPHA * (EEv[k] + sa_ccr_addon(trade_list, t)[0]), effective_maturity(trade_list, t))
                    for k, t in enumerate(TQ)])
    return c, f1, kva(TQ, cap, base.P(TQ), Scp, COC)


c_b, f_b, k_b = CVA, FCA, KVA
c_s, f_s, k_s = xva_of([new], [new_tr])
c_w, f_w, k_w = xva_of(swaps + [new], trades + [new_tr])
ann = new.annuity0(base) * new.notional
lines += ["", "## Q - Pricing a new 10Y payer swap ($10M) for this client", "",
          "| | CVA | FCA | KVA | total | as bp on the fixed rate |", "|---|---|---|---|---|---|",
          f"| Stand-alone (first trade with this client) | ${c_s:,.0f} | ${f_s:,.0f} | ${k_s:,.0f} | ${c_s+f_s+k_s:,.0f} | {1e4*(c_s+f_s+k_s)/ann:.1f} bp |",
          f"| Incremental (added to the existing book) | ${c_w-c_b:,.0f} | ${f_w-f_b:,.0f} | ${k_w-k_b:,.0f} | "
          f"${(c_w-c_b)+(f_w-f_b)+(k_w-k_b):,.0f} | {1e4*((c_w-c_b)+(f_w-f_b)+(k_w-k_b))/ann:.1f} bp |",
          "", f"Par rate {par_new:.3%}: quote about {par_new + ((c_w-c_b)+(f_w-f_b)+(k_w-k_b))/ann:.3%} to this client "
          f"instead of {par_new + (c_s+f_s+k_s)/ann:.3%} for a new client - the existing book makes the trade cheaper."]
out.update(quote_standalone_bp=1e4 * (c_s + f_s + k_s) / ann, quote_incremental_bp=1e4 * ((c_w - c_b) + (f_w - f_b) + (k_w - k_b)) / ann)
lines += ["", f"Total run time {time.time()-t_all:.0f} s"]

(ROOT / "results" / "day7_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day7_results.json").write_text(json.dumps(out, indent=2, default=float))
print("\n".join(lines))

# ================= figures =================
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].bar([f"{int(t)}Y" for t in KEY_TENORS], kr, color=["crimson" if v > 0 else "C2" for v in kr])
axs[0].axhline(0, color="k", lw=0.8); axs[0].set_title("CVA delta by key rate (\\$ per +1 bp)")
axs[0].grid(alpha=0.3, axis="y")
axs[1].bar([f"{int(t)}Y" for t in CDS_T], cs01, color=["crimson" if v > 0 else "C2" for v in cs01])
axs[1].axhline(0, color="k", lw=0.8)
axs[1].set_title(f"CVA CS01 by CDS tenor (\\$ per +1 bp), total \\${cs01.sum():,.0f}")
axs[1].grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d7_greeks.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
yy = np.arange(len(sc_rows))
ax.barh(yy + 0.2, [r[1] / 1e3 for r in sc_rows], height=0.4, color="grey", label="Unhedged P&L from CVA")
ax.barh(yy - 0.2, [r[2] / 1e3 for r in sc_rows], height=0.4, color="C0", label="Hedged P&L")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in sc_rows]); ax.invert_yaxis()
ax.set_xlabel("$ thousands"); ax.set_title("CVA hedge under large market shocks (full revaluation)")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3, axis="x")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d7_hedge.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
steps = [("Risk-free\nvalue", V0), ("CVA", -CVA), ("DVA", DVA), ("FCA", -FCA), ("FBA", FBA), ("KVA", -KVA)]
cum = 0.0
for i, (lab, v) in enumerate(steps):
    if i == 0:
        ax.bar(i, v / 1e3, color="grey"); cum = v
    else:
        ax.bar(i, v / 1e3, bottom=cum / 1e3, color="crimson" if v < 0 else "C2"); cum += v
    ax.text(i, (cum if i else v) / 1e3, f"{v/1e3:+,.1f}k", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
ax.bar(len(steps), cum / 1e3, color="k"); ax.text(len(steps), cum / 1e3, f"{cum/1e3:,.1f}k", ha="center", va="top", fontsize=8)
ax.set_xticks(range(len(steps) + 1)); ax.set_xticklabels([s[0] for s in steps] + ["All-in\nvalue"])
ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("$ thousands")
ax.set_title("From risk-free value to all-in value: the XVA stack")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d7_xva.png", dpi=160); plt.close(fig)
print("figures written")
