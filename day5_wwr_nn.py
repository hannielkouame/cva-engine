"""Day 5 - Wrong-way risk and learning future values with a neural network.

Part A (wrong-way risk)
  W1  Path-dependent hazard still reprices the CDS curve on average
  W2  beta = 0 gives back the independent CVA exactly
  W3  CVA as a function of the rate/credit dependence beta
Part B (regression of future values, "Deep LSM")
  N1  Labels (pathwise discounted future cash flows) are unbiased for V(t)
  N2  Polynomial LSM per date vs one neural network V(t, x): value error, EE, CVA
  N3  Sample efficiency: error vs number of training paths
Figures: d5_wwr.png, d5_nn_fit.png, d5_nn_exposure.png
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
from portfolio import demo_portfolio, engine_trades, to_swaps
from credit import bootstrap
from xva import cva
from wwr import path_survival, cva_wwr
from neural_exposure import netted_cashflows, future_value_labels, poly_fit_predict, nn_fit_predict
import cvaengine

A, SIGMA = 0.03, 0.01
curve = demo_curve(); hw = HullWhite(A, SIGMA, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
TQ = np.round(np.linspace(0.0, 15.0, 61), 10)
trades = demo_portfolio(curve); swaps = to_swaps(trades)
eng = cvaengine.Engine(A, SIGMA, NSS, TQ.tolist(), engine_trades(trades))
hz = bootstrap(curve, [1, 3, 5, 7, 10, 15.0], np.array([80, 110, 140, 155, 170, 180]) * 1e-4, 0.4)
R = 0.4
lines = ["# Day 5 - Wrong-way risk and neural-network exposure", ""]
out = {}

# ================= Part A: wrong-way risk =================
N = 100_000
x, D = hw.simulate(TQ, N, seed=55)
V = eng.value_paths(x)
dEE = (D * np.maximum(V, 0)).mean(0)
cva_ind = cva(TQ, dEE, hz, R)
lines += ["## Part A - Wrong-way risk", "",
          "Hazard on each path: lambda = m(t) h_CDS(t) exp(beta x(t)); m(t) keeps the average survival on the CDS curve.",
          "beta = 25 means +100 bp in rates multiplies the hazard by e^0.25 = 1.28.", "",
          f"Independent CVA (Day 4 method, same paths): ${cva_ind:,.0f}", "",
          "| beta | +100 bp rates -> hazard x | CVA | vs independent | max CDS repricing error |",
          "|---|---|---|---|---|"]
betas = [-100, -50, -25, 0, 25, 50, 100]
cut = int(np.argmin(abs(TQ - 7.5)))          # book is payer-like before ~7.5Y, receiver-like after
res_w, early, late = [], [], []
for b in betas:
    S, mult = path_survival(TQ, x, hz, b)
    c = cva_wwr(TQ, V, D, S, R)
    c1 = cva_wwr(TQ[:cut + 1], V[:, :cut + 1], D[:, :cut + 1], S[:, :cut + 1], R)
    err = np.max(np.abs(S.mean(0) - hz.survival(TQ)))
    res_w.append(c); early.append(c1); late.append(c - c1)
    lines.append(f"| {b:+d} | {np.exp(b/100):.2f} | ${c:,.0f} | {c/cva_ind-1:+.1%} | {err:.1e} |")
    if b == 0:
        out["W2_beta0_vs_independent"] = c / cva_ind - 1
out["wwr"] = dict(zip(map(str, betas), res_w))
corr_e = np.corrcoef(V[:, int(np.argmin(abs(TQ-4)))], x[:, int(np.argmin(abs(TQ-4)))])[0, 1]
corr_l = np.corrcoef(V[:, int(np.argmin(abs(TQ-11)))], x[:, int(np.argmin(abs(TQ-11)))])[0, 1]
lines += ["", f"The book changes direction: corr(value, rates) = {corr_e:+.2f} at 4Y but {corr_l:+.2f} at 11Y. "
          "So each sign of beta is wrong-way on one part of the book's life:", "",
          "| beta | CVA years 0-7.5 | CVA years 7.5-15 |", "|---|---|---|"]
for b, e1, l1 in zip(betas, early, late):
    lines.append(f"| {b:+d} | ${e1:,.0f} | ${l1:,.0f} |")

# single payer swap: clean one-directional case
from swap import Swap
par10 = Swap(1, 0, 10).par_rate(curve)
T10 = TQ[TQ <= 10 + 1e-9]
e1 = cvaengine.Engine(A, SIGMA, NSS, T10.tolist(), [dict(notional=1e7, fixed_rate=par10, maturity=10.0, payer=True, start=0.0)])
x1, D1 = x[:, :len(T10)], D[:, :len(T10)]
V1 = e1.value_paths(np.ascontiguousarray(x1))
single = []
for b in betas:
    S1, _ = path_survival(T10, x1, hz, b)
    single.append(cva_wwr(T10, V1, D1, S1, R))
lines += ["", "Single 10Y payer swap ($10M) - exposure only rises with rates:", "",
          "| beta | CVA | vs independent |", "|---|---|---|"]
s0 = single[betas.index(0)]
for b, c in zip(betas, single):
    lines.append(f"| {b:+d} | ${c:,.0f} | {c/s0-1:+.1%} |")
out["wwr_single"] = dict(zip(map(str, betas), single))

# ================= Part B: neural network =================
lines += ["", "## Part B - Learning future values from cash flows", ""]
N_TR, N_TE = 20_000, 50_000
x_tr, D_tr = hw.simulate(TQ, N_TR, seed=101)
x_te, D_te = hw.simulate(TQ, N_TE, seed=202)
CF = netted_cashflows(swaps, TQ, x_tr, hw)
Y = future_value_labels(CF, D_tr)
V_tr = eng.value_paths(x_tr)
V_te = eng.value_paths(x_te)

# N1: unbiased labels
bias = (Y - V_tr).mean(0); se = (Y - V_tr).std(0) / np.sqrt(N_TR)
z = np.max(np.abs(bias[1:-1] / se[1:-1]))
noise = (Y - V_tr).std(0)[1:-1].mean()
lines += [f"- N1: labels vs exact value on {N_TR:,} training paths: max |bias| z-score over dates = {z:.2f}; "
          f"label noise (std) ~ ${noise:,.0f} vs typical value size ${np.abs(V_tr).mean():,.0f}"]
out["N1_max_z"] = float(z)


def scores(pred, name, secs):
    err = pred[:, 1:-1] - V_te[:, 1:-1]
    rmse = np.sqrt(np.mean(err ** 2))
    dEE_p = (D_te * np.maximum(pred, 0)).mean(0)
    c = cva(TQ, dEE_p, hz, R)
    ee_err = np.max(np.abs(np.maximum(pred, 0).mean(0) - np.maximum(V_te, 0).mean(0)))
    return dict(name=name, rmse=rmse, cva=c, ee_err=ee_err, secs=secs)


dEE_true = (D_te * np.maximum(V_te, 0)).mean(0)
cva_true = cva(TQ, dEE_true, hz, R)
rows = []
preds = {}
for deg in [2, 3, 5]:
    t0 = time.time(); p = poly_fit_predict(x_tr, Y, x_te, deg); s = time.time() - t0
    rows.append(scores(p, f"Polynomial LSM, degree {deg} (60 regressions)", s)); preds[f"poly{deg}"] = p
t0 = time.time(); p_nn, net = nn_fit_predict(TQ, x_tr, Y, x_te, epochs=60); s = time.time() - t0
rows.append(scores(p_nn, "Neural network V(t,x), one model for all dates", s)); preds["nn"] = p_nn

lines += ["", f"- N2: trained on {N_TR:,} paths of noisy labels, tested on {N_TE:,} new paths against the exact value",
          "", "| method | value RMSE | max EE error | CVA | CVA error | fit time |", "|---|---|---|---|---|---|",
          f"| Exact (closed form, Day 3 engine) | - | - | ${cva_true:,.0f} | - | - |"]
for r in rows:
    lines.append(f"| {r['name']} | ${r['rmse']:,.0f} | ${r['ee_err']:,.0f} | ${r['cva']:,.0f} | "
                 f"{r['cva']/cva_true-1:+.2%} | {r['secs']:.1f} s |")
out["N2"] = {r["name"]: {k: float(v) for k, v in r.items() if k != "name"} for r in rows}
out["cva_true_test"] = cva_true

# N3: sample efficiency
lines += ["", "- N3: value RMSE vs number of training paths", "",
          "| training paths | polynomial deg 3 | neural network |", "|---|---|---|"]
eff = []
for n_tr in [1_000, 5_000, 20_000]:
    p3 = poly_fit_predict(x_tr[:n_tr], Y[:n_tr], x_te, 3)
    pn, _ = nn_fit_predict(TQ, x_tr[:n_tr], Y[:n_tr], x_te, steps=6000)
    r3 = np.sqrt(np.mean((p3[:, 1:-1] - V_te[:, 1:-1]) ** 2)); rn = np.sqrt(np.mean((pn[:, 1:-1] - V_te[:, 1:-1]) ** 2))
    eff.append((n_tr, r3, rn))
    lines.append(f"| {n_tr:,} | ${r3:,.0f} | ${rn:,.0f} |")
out["N3"] = eff

(ROOT / "results" / "day5_results.md").write_text("\n".join(lines) + "\n")
(ROOT / "results" / "day5_results.json").write_text(json.dumps(out, indent=2, default=float))
print("\n".join(lines))

# ================= figures =================
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ax = axs[0]
ax.plot(betas, np.array(single) / 1e3, "o-", lw=2, color="crimson")
ax.axhline(s0 / 1e3, color="grey", ls="--", label="Independent")
ax.axvspan(0, max(betas), color="crimson", alpha=0.07); ax.axvspan(min(betas), 0, color="C2", alpha=0.07)
ax.set_title("Single 10Y payer swap"); ax.set_xlabel("beta (+100 bp rates -> hazard x e^(beta/100))")
ax.set_ylabel("CVA ($ thousands)"); ax.legend(); ax.grid(alpha=0.3)
ax.text(0.97, 0.05, "wrong-way", color="crimson", transform=ax.transAxes, ha="right")
ax.text(0.03, 0.9, "right-way", color="C2", transform=ax.transAxes)
ax = axs[1]
ax.plot(betas, np.array(early) / 1e3, "o-", lw=2, color="C0", label="Years 0-7.5 (book acts as payer)")
ax.plot(betas, np.array(late) / 1e3, "s-", lw=2, color="C1", label="Years 7.5-15 (book acts as receiver)")
ax.plot(betas, np.array(res_w) / 1e3, "^-", lw=2.5, color="k", label="Total")
ax.set_title("5-swap portfolio: direction changes over time"); ax.set_xlabel("beta")
ax.set_ylabel("CVA ($ thousands)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d5_wwr.png", dpi=160); plt.close(fig)

k = int(np.argmin(abs(TQ - 3.0)))
o = np.argsort(x_te[:, k])
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(100 * x_tr[:4000, k], Y[:4000, k] / 1e6, s=3, alpha=0.25, color="grey", label="Noisy labels (realised future cash flows)")
ax.plot(100 * x_te[o, k], V_te[o, k] / 1e6, color="k", lw=2.5, label="Exact value")
ax.plot(100 * x_te[o, k], preds["poly3"][o, k] / 1e6, color="C0", lw=1.5, ls="--", label="Polynomial LSM (deg 3)")
ax.plot(100 * x_te[o, k], preds["nn"][o, k] / 1e6, color="crimson", lw=1.5, label="Neural network")
ax.set_xlim(np.percentile(100 * x_te[:, k], [0.5, 99.5]))
ax.set_ylim(np.percentile(Y[:, k] / 1e6, [1, 99]))
ax.set_xlabel("Rate state x(3Y) (%)"); ax.set_ylabel("Portfolio value at 3Y ($ millions)")
ax.set_title("Learning the value function from noisy simulated cash flows")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d5_nn_fit.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(TQ, np.maximum(V_te, 0).mean(0) / 1e3, color="k", lw=2.5, label="Exact")
ax.plot(TQ, np.maximum(preds["poly3"], 0).mean(0) / 1e3, color="C0", ls="--", lw=1.5, label="Polynomial LSM (deg 3)")
ax.plot(TQ, np.maximum(preds["nn"], 0).mean(0) / 1e3, color="crimson", lw=1.5, label="Neural network")
ax.set_xlabel("Time (years)"); ax.set_ylabel("Expected exposure ($ thousands)")
ax.set_title("Exposure profile from regression vs exact")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "d5_nn_exposure.png", dpi=160); plt.close(fig)
print("figures written")
