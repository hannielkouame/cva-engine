"""Day 3 - Netted exposure of a 5-swap portfolio, C++ engine.

  X1  C++ simulation = Python simulation (same random numbers)
  X2  C++ portfolio value = Python portfolio value (same paths)
  X3  Speed: Python vs C++ for the full pipeline
  X4  Exposure profile: EE, ENE, PFE 95%, EPE, Effective EPE, netting benefit
  X5  Sanity: single-swap EE from the C++ engine = Jamshidian swaption
Figures: figures/d3_exposure_profile.png, figures/d3_netting.png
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
from portfolio import demo_portfolio, to_swaps, engine_trades, exposure_stats, epe_metrics
from swap import Swap
from swaption import swaption_jamshidian
import cvaengine

A, SIGMA = 0.03, 0.01
curve = demo_curve()
hw = HullWhite(A, SIGMA, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
TIMES = np.round(np.linspace(0.0, 15.0, 61), 10)       # quarterly to 15Y
trades = demo_portfolio(curve)
swaps = to_swaps(trades)
eng = cvaengine.Engine(A, SIGMA, NSS, TIMES.tolist(), engine_trades(trades))

lines = ["# Day 3 - Netted exposure, C++ engine", "", "Portfolio (one counterparty):", ""]
for t in trades:
    lines.append(f"- {t['name']}: ${t['notional']/1e6:.0f}M at {t['fixed_rate']:.3%}")
out = {}

# ---------- X1: same normals -> same paths ----------
n = 2_000
rng = np.random.default_rng(1)
Z1, Z2 = rng.standard_normal((n, len(TIMES) - 1)), rng.standard_normal((n, len(TIMES) - 1))
xc, Dc = eng.simulate_from_normals(Z1, Z2)
# Python reference with the same normals
xp, Ip = np.zeros_like(xc), np.zeros_like(xc)
for k in range(1, len(TIMES)):
    dt = TIMES[k] - TIMES[k - 1]; e = np.exp(-A * dt)
    vx = SIGMA**2 / (2 * A) * (1 - e * e)
    vi = SIGMA**2 / A**2 * (dt - 2 * (1 - e) / A + (1 - e * e) / (2 * A))
    c = SIGMA**2 / (2 * A * A) * (1 - e) ** 2
    l11 = np.sqrt(vx); l21 = c / l11; l22 = np.sqrt(vi - l21 * l21)
    xp[:, k] = xp[:, k - 1] * e + l11 * Z1[:, k - 1]
    Ip[:, k] = Ip[:, k - 1] + xp[:, k - 1] * (1 - e) / A + l21 * Z1[:, k - 1] + l22 * Z2[:, k - 1]
Dp = curve.P(TIMES) * np.exp(-0.5 * hw.V(0.0, TIMES) - Ip)
dx, dD = np.abs(xc - xp).max(), np.abs(Dc - Dp).max()
lines += ["", "## X1 - C++ vs Python simulation (same normals)", "",
          f"- max |x difference| = {dx:.2e}, max |discount factor difference| = {dD:.2e}"]

# ---------- X2: same paths -> same portfolio value ----------
Vc = eng.value_paths(xp)
Vp = sum(s.mtm(hw, TIMES, xp) for s in swaps)
dV = np.abs(Vc - Vp).max()
lines += ["", "## X2 - C++ vs Python portfolio value (same paths)", "",
          f"- max |difference| = ${dV:.2e} on values up to ${np.abs(Vp).max():,.0f}"]
out["X1_max_diff"] = float(max(dx, dD)); out["X2_max_diff_dollars"] = float(dV)

# ---------- X3: speed ----------
N = 100_000
t0 = time.time()
x, D = hw.simulate(TIMES, N, seed=9)
Vpy = sum(s.mtm(hw, TIMES, x) for s in swaps)
st_py = exposure_stats(Vpy, D)
t_py = time.time() - t0
del Vpy
t0 = time.time()
res = eng.run(N, 9, 0.95, False)
t_cpp = time.time() - t0
lines += ["", f"## X3 - Speed, {N:,} paths x {len(TIMES)} dates x 5 swaps", "",
          f"- Python (NumPy, vectorised): {t_py:.2f} s", f"- C++ (single core): {t_cpp:.2f} s",
          f"- speed-up: {t_py / t_cpp:.1f}x"]
out.update(t_python=t_py, t_cpp=t_cpp)

# statistical agreement of the two independent runs
k5 = int(np.argmin(abs(TIMES - 5)))
lines.append(f"- EE at 5Y: Python ${st_py['EE'][k5]:,.0f}, C++ ${res['EE'][k5]:,.0f} (different random numbers)")

# ---------- X4: exposure profile ----------
N4 = 200_000
t0 = time.time()
r = eng.run(N4, 2026, 0.95, False)
t4 = time.time() - t0
EE, ENE, PFE, G = r["EE"], r["ENE"], r["PFE"], r["EE_gross"]
m = epe_metrics(TIMES, EE)
kp = int(np.argmax(PFE)); ke = int(np.argmax(EE))
net_benefit = 1 - np.sum(EE[1:] * np.diff(TIMES)) / np.sum(G[1:] * np.diff(TIMES))
lines += ["", f"## X4 - Exposure profile ({N4:,} paths, {t4:.1f} s)", "",
          f"- Portfolio value today: ${r['mean_V'][0]:,.0f}",
          f"- Peak EE: ${EE[ke]:,.0f} at {TIMES[ke]:.2f}Y",
          f"- Peak PFE 95%: ${PFE[kp]:,.0f} at {TIMES[kp]:.2f}Y",
          f"- EPE (1Y): ${m['EPE_1y']:,.0f}; Effective EPE (1Y, Basel): ${m['EffEPE_1y']:,.0f}",
          f"- Lifetime EPE: ${m['EPE_life']:,.0f}",
          f"- Netting benefit (time-averaged EE, netted vs trade-by-trade): {net_benefit:.1%}",
          "", "| t | EE | PFE 95% | ENE | EE without netting |", "|---|---|---|---|---|"]
for t in [0.25, 1, 2, 3, 5, 7, 10, 12, 14.75]:
    k = int(np.argmin(abs(TIMES - t)))
    lines.append(f"| {t} | ${EE[k]:,.0f} | ${PFE[k]:,.0f} | ${ENE[k]:,.0f} | ${G[k]:,.0f} |")
out.update(peak_EE=float(EE[ke]), peak_PFE=float(PFE[kp]), netting_benefit=float(net_benefit), **{k: float(v) for k, v in m.items()})

# ---------- X5: single swap through C++ vs Jamshidian ----------
par10 = Swap(1, 0, 10).par_rate(curve)
single = cvaengine.Engine(A, SIGMA, NSS, TIMES.tolist(),
                          [dict(notional=1e7, fixed_rate=par10, maturity=10.0, payer=True, start=0.0)])
rs = single.run(200_000, 5, 0.95, False)
lines += ["", "## X5 - C++ single-swap discounted EE vs Jamshidian", "", "| t | C++ | Jamshidian | rel. error |", "|---|---|---|---|"]
errs = []
for t in [2, 5, 8]:
    k = int(np.argmin(abs(TIMES - t)))
    cf = swaption_jamshidian(hw, t, np.arange(t + 0.5, 10.01, 0.5), par10, notional=1e7)
    errs.append(abs(rs["dEE"][k] / cf - 1))
    lines.append(f"| {t} | ${rs['dEE'][k]:,.0f} | ${cf:,.0f} | {rs['dEE'][k]/cf-1:+.3%} |")
out["X5_max_rel_err"] = float(max(errs))

(ROOT / "results" / "day3_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day3_results.json").write_text(json.dumps(out, indent=2))
np.savez(ROOT / "results" / "day3_profile.npz", times=TIMES, **{k: v for k, v in r.items()})
print("\n".join(lines))

# ---------- figures ----------
M = 1e6
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.fill_between(TIMES, 0, PFE / M, alpha=0.15, color="C0")
ax.plot(TIMES, PFE / M, lw=2, color="C0", label="PFE 95%")
ax.plot(TIMES, EE / M, lw=2.2, color="crimson", label="Expected exposure (EE)")
ax.plot(TIMES, ENE / M, lw=1.8, color="C2", label="Expected negative exposure (ENE)")
ax.axhline(0, color="k", lw=0.8)
ax.axhline(m["EPE_life"] / M, color="crimson", ls=":", lw=1.2, label=f"Lifetime EPE ${m['EPE_life']/M:.2f}M")
ax.set_xlabel("Time (years)"); ax.set_ylabel("$ millions")
ax.set_title("Netted exposure of a 5-swap portfolio with one counterparty")
ax.set_ylim(top=PFE.max() / M * 1.35)
ax.legend(fontsize=8, loc="upper center", ncol=2); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d3_exposure_profile.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(TIMES, G / M, lw=2, color="grey", label="Without netting (sum of each trade's exposure)")
ax.plot(TIMES, EE / M, lw=2.2, color="crimson", label="With netting")
ax.fill_between(TIMES, EE / M, G / M, alpha=0.2, color="C2", label=f"Netting benefit ({net_benefit:.0%})")
ax.set_xlabel("Time (years)"); ax.set_ylabel("Expected exposure ($ millions)")
ax.set_title("Why netting agreements matter")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d3_netting.png", dpi=160); plt.close(fig)
print("figures written")
