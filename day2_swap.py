"""Day 2 - Value an interest-rate swap on every Hull-White path and future date.

Checks
  S1  Today's value from the simulation = closed form (par swap is worth 0)
  S2  Martingale test: E[D(0,t) V(t)] + PV of cash flows already paid = V(0)
  S3  Discounted positive part of the future swap value = Jamshidian swaption
      formula (this IS the expected exposure we need for CVA)
  S4  Strike sweep: 5Y-into-5Y swaption, Monte Carlo vs closed form
Figures
  figures/d2_mtm_fan.png, figures/d2_swaption_check.png
"""
import sys, time, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
from curve import demo_curve
from hull_white import HullWhite
from swap import Swap
from swaption import swaption_jamshidian

A, SIGMA, N_PATHS, NOTIONAL = 0.03, 0.01, 100_000, 10_000_000
curve = demo_curve()
hw = HullWhite(A, SIGMA, curve)
TIMES = np.round(np.linspace(0.0, 10.0, 41), 10)          # quarterly
x, D = hw.simulate(TIMES, N_PATHS, seed=21)

par = Swap(NOTIONAL, 0.0, 10.0).par_rate(curve)
swap = Swap(NOTIONAL, par, 10.0, payer=True)
off = Swap(NOTIONAL, par + 0.005, 10.0, payer=True)       # off-market (+50 bp)

lines = ["# Day 2 - Swap valuation under Hull-White", "",
         f"10Y payer swap, notional ${NOTIONAL:,.0f}, fixed semi-annual, float quarterly; "
         f"{N_PATHS:,} paths, quarterly grid", "", f"10Y par swap rate: {par:.4%}", ""]
out = {"par_rate": par}

t0 = time.time()
V = swap.mtm(hw, TIMES, x)
Voff = off.mtm(hw, TIMES, x)
t_val = time.time() - t0
lines.append(f"Valuing 2 swaps x {N_PATHS:,} paths x 41 dates: {t_val:.2f} s")

# ---------- S1 ----------
lines += ["", "## S1 - Value today", "",
          f"- Par swap: closed form ${swap.value0(curve):,.2f}, simulation ${V[:, 0].mean():,.2f}",
          f"- Off-market (+50 bp): closed form ${off.value0(curve):,.2f}, simulation ${Voff[:, 0].mean():,.2f}"]

# ---------- S2 ----------
lines += ["", "## S2 - Martingale test on the off-market swap", "",
          "| t | E[D V(t)] + paid cash flows | V(0) | difference | z-score |", "|---|---|---|---|---|"]
v0 = off.value0(curve); zs = []
for t in [1.0, 2.5, 5.0, 7.5, 9.75]:
    k = int(np.argmin(abs(TIMES - t)))
    pv = D[:, k] * Voff[:, k]
    m, se = pv.mean() + off.pv0_cashflows_until(curve, t), pv.std(ddof=1) / np.sqrt(N_PATHS)
    z = (m - v0) / se; zs.append(abs(z))
    lines.append(f"| {t} | ${m:,.0f} | ${v0:,.0f} | ${m - v0:+,.0f} | {z:+.2f} |")
out["S2_max_abs_z"] = float(max(zs))

# ---------- S3 ----------
lines += ["", "## S3 - Discounted expected positive value = payer swaption (Jamshidian)", "",
          "| t | MC E[D max(V(t),0)] | Jamshidian | rel. error | z-score |", "|---|---|---|---|---|"]
zs = []
for t in [1.0, 3.0, 5.0, 7.0, 9.0]:
    k = int(np.argmin(abs(TIMES - t)))
    pe = D[:, k] * np.maximum(V[:, k], 0)
    m, se = pe.mean(), pe.std(ddof=1) / np.sqrt(N_PATHS)
    rem = swap.fixed_dates[swap.fixed_dates > t + 1e-9]
    cf = swaption_jamshidian(hw, t, rem, par, payer=True, notional=NOTIONAL)
    z = (m - cf) / se; zs.append(abs(z))
    lines.append(f"| {t} | ${m:,.0f} | ${cf:,.0f} | {m/cf-1:+.3%} | {z:+.2f} |")
out["S3_max_abs_z"] = float(max(zs))

# ---------- S4 ----------
TIMES5 = np.round(np.linspace(0.0, 5.0, 21), 10)
x5, D5 = hw.simulate(TIMES5, N_PATHS, seed=33)
fwd = Swap(1.0, 0.0, 10.0, start=5.0).par_rate(curve)
strikes = fwd + np.array([-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02])
mc, se, cf = [], [], []
for K in strikes:
    s = Swap(NOTIONAL, K, 10.0, payer=True, start=5.0)
    pay = D5[:, -1] * np.maximum(s.mtm(hw, TIMES5, x5)[:, -1], 0)
    mc.append(pay.mean()); se.append(pay.std(ddof=1) / np.sqrt(N_PATHS))
    cf.append(swaption_jamshidian(hw, 5.0, s.fixed_dates, K, payer=True, notional=NOTIONAL))
mc, se, cf = map(np.array, (mc, se, cf))
z4 = (mc - cf) / se
out["S4_max_abs_z"] = float(np.max(abs(z4)))
lines += ["", f"## S4 - 5Y-into-5Y payer swaption, forward swap rate {fwd:.4%}", "",
          "| strike | Monte Carlo | Jamshidian | z-score |", "|---|---|---|---|"]
for K, m, c, z in zip(strikes, mc, cf, z4):
    lines.append(f"| {K:.3%} | ${m:,.0f} | ${c:,.0f} | {z:+.2f} |")

(ROOT / "results" / "day2_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day2_results.json").write_text(json.dumps(out, indent=2))
print("\n".join(lines))

# ---------- figures ----------
fig, ax = plt.subplots(figsize=(7, 4))
q = np.percentile(V / 1e6, [2.5, 25, 50, 75, 97.5], axis=0)
ax.fill_between(TIMES, q[0], q[4], alpha=0.18, color="C0", label="2.5-97.5%")
ax.fill_between(TIMES, q[1], q[3], alpha=0.35, color="C0", label="25-75%")
for i in range(5):
    ax.plot(TIMES, V[i] / 1e6, lw=0.7, color="grey")
ax.plot(TIMES, V.mean(0) / 1e6, color="crimson", lw=2, label="Mean")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Time (years)"); ax.set_ylabel("Swap value ($ millions)")
ax.set_title("10Y payer swap ($10M): simulated value over its life")
ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d2_mtm_fan.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
bp = 1e4 * (strikes - fwd)
ax.plot(bp, cf / 1e3, "-", lw=2, color="k", label="Jamshidian closed form")
ax.errorbar(bp, mc / 1e3, yerr=2 * se / 1e3, fmt="o", color="crimson", capsize=3, label="Monte Carlo ± 2 SE")
ax.set_xlabel("Strike - forward swap rate (bp)"); ax.set_ylabel("Price ($ thousands)")
ax.set_title("5Y-into-5Y payer swaption, $10M: simulation vs closed form")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d2_swaption_check.png", dpi=160); plt.close(fig)
print("figures written")
