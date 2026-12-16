"""Day 1 - Hull-White short-rate model: simulate and prove it reprices today's curve.

Checks
  C1  Monte Carlo discount factors E[D(0,T)] match the curve P(0,T)
  C2  The closed-form bond P(t,T; x_t) is consistent: E[D(0,t) P(t,T)] = P(0,T)
  C3  Mean and variance of r(t) match the analytic formulas
  C4  An independent Euler scheme on dr = (theta - a r)dt + sigma dW agrees
Figures
  figures/d1_curve.png, figures/d1_rate_fan.png, figures/d1_repricing.png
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

A, SIGMA = 0.03, 0.01          # typical USD one-factor values (3% mean reversion, 100 bp vol)
N_PATHS = 100_000
TIMES = np.linspace(0.0, 30.0, 121)   # quarterly grid to 30Y

curve = demo_curve()
hw = HullWhite(A, SIGMA, curve)
out = {"a": A, "sigma": SIGMA, "n_paths": N_PATHS}
lines = ["# Day 1 - Hull-White results", "",
         f"a = {A}, sigma = {SIGMA}, {N_PATHS:,} paths (antithetic), quarterly grid to 30Y", ""]

t0 = time.time()
x, D = hw.simulate(TIMES, N_PATHS, seed=7)
t_sim = time.time() - t0
lines.append(f"Simulation time: {t_sim:.2f} s")

# ---------- C1: repricing the curve ----------
lines += ["", "## C1 - Monte Carlo discount factors vs curve", "",
          "| T | P(0,T) curve | MC | error (bp of price) | z-score |", "|---|---|---|---|---|"]
c1 = []
for T in [1, 2, 5, 10, 20, 30]:
    k = int(np.argmin(abs(TIMES - T)))
    mc, se = D[:, k].mean(), D[:, k].std(ddof=1) / np.sqrt(N_PATHS)
    p = float(curve.P(T))
    z = (mc - p) / se
    c1.append(abs(z))
    lines.append(f"| {T} | {p:.6f} | {mc:.6f} | {1e4*(mc-p):+.2f} | {z:+.2f} |")
out["C1_max_abs_z"] = float(max(c1))

# ---------- C2: bond formula consistency ----------
lines += ["", "## C2 - Closed-form bond inside the simulation: E[D(0,t) P(t,T)] = P(0,T)", "",
          "| t | T | P(0,T) | MC | z-score |", "|---|---|---|---|---|"]
c2 = []
for t, T in [(1, 5), (5, 10), (10, 30), (20, 30)]:
    k = int(np.argmin(abs(TIMES - t)))
    vals = D[:, k] * hw.bond(t, T, x[:, k])
    mc, se = vals.mean(), vals.std(ddof=1) / np.sqrt(N_PATHS)
    p = float(curve.P(T))
    z = (mc - p) / se
    c2.append(abs(z))
    lines.append(f"| {t} | {T} | {p:.6f} | {mc:.6f} | {z:+.2f} |")
out["C2_max_abs_z"] = float(max(c2))

# ---------- C3: distribution of r(t) ----------
r = hw.short_rate(TIMES, x)
lines += ["", "## C3 - Short-rate mean and standard deviation", "",
          "| t | mean analytic | mean MC | stdev analytic | stdev MC |", "|---|---|---|---|---|"]
for t in [1, 5, 10, 30]:
    k = int(np.argmin(abs(TIMES - t)))
    lines.append(f"| {t} | {hw.mean_r(t):.4%} | {r[:, k].mean():.4%} | "
                 f"{np.sqrt(hw.var_r(t)):.4%} | {r[:, k].std():.4%} |")

# ---------- C4: independent Euler scheme ----------
T_E, N_E = 10.0, 50_000
t0 = time.time()
rE, DE = hw.simulate_euler(T_E, n_steps=2520, n_paths=N_E, seed=11)
t_e = time.time() - t0
pE, seE = DE.mean(), DE.std(ddof=1) / np.sqrt(N_E)
zE = (pE - curve.P(T_E)) / seE
lines += ["", "## C4 - Independent Euler scheme (daily steps, 10Y)", "",
          f"- P(0,10): curve {float(curve.P(T_E)):.6f}, Euler {pE:.6f} (z = {zE:+.2f})",
          f"- mean r(10): analytic {hw.mean_r(T_E):.4%}, Euler {rE.mean():.4%}",
          f"- Euler time {t_e:.1f} s for {N_E:,} paths vs exact scheme {t_sim:.2f} s for {N_PATHS:,} paths on 120 dates"]
out["C4_z"] = float(zE)
out["sim_seconds"] = t_sim

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "day1_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day1_results.json").write_text(json.dumps(out, indent=2))
print("\n".join(lines))

# ---------- figures ----------
(ROOT / "figures").mkdir(exist_ok=True)
tt = np.linspace(0.0, 30, 301)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(tt, 100 * curve.zero(tt), lw=2, label="Zero rate z(0,t)")
ax.plot(tt, 100 * curve.fwd(tt), lw=2, ls="--", label="Instantaneous forward f(0,t)")
ax.set_xlabel("Maturity (years)"); ax.set_ylabel("Rate (%)")
ax.set_title("Initial yield curve (Nelson-Siegel-Svensson)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d1_curve.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
q = np.percentile(100 * r, [5, 25, 50, 75, 95], axis=0)
ax.fill_between(TIMES, q[0], q[4], alpha=0.18, color="C0", label="5-95%")
ax.fill_between(TIMES, q[1], q[3], alpha=0.35, color="C0", label="25-75%")
for i in range(6):
    ax.plot(TIMES, 100 * r[i], lw=0.7, color="grey", alpha=0.8)
ax.plot(TIMES, 100 * hw.mean_r(TIMES), color="crimson", lw=2, label="E[r(t)] analytic")
ax.plot(TIMES, 100 * curve.fwd(TIMES), color="k", ls="--", lw=1, label="f(0,t)")
ax.set_xlabel("Time (years)"); ax.set_ylabel("Short rate (%)")
ax.set_title(f"Hull-White short rate, a = {A}, sigma = {SIGMA*1e4:.0f} bp")
ax.legend(loc="upper left", fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d1_rate_fan.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
mc = D.mean(axis=0); se = D.std(axis=0, ddof=1) / np.sqrt(N_PATHS)
err = 1e4 * (mc - curve.P(TIMES))
ax.plot(TIMES, err, lw=1.6, label="MC - curve")
ax.fill_between(TIMES, -2e4 * se, 2e4 * se, alpha=0.25, color="grey", label="±2 standard errors")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("Maturity (years)"); ax.set_ylabel("Error (bp of price)")
ax.set_title("Repricing the initial curve: error stays inside Monte Carlo noise")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d1_repricing.png", dpi=160); plt.close(fig)
print("figures written")
