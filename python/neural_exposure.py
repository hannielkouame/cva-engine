"""Learning future portfolio values from simulated cash flows (regression / "Deep LSM").

For exotic trades there is no closed form for the value V(t) on each path.
Banks instead regress the realised, discounted FUTURE cash flows on the
state at t:  E[ sum_{T_j > t} D(t,T_j) CF_j  |  state(t) ] = V(t).
The labels are noisy but unbiased, so a flexible regressor learns V.

Two regressors:
  - polynomial least squares, one regression per date (Longstaff-Schwartz style)
  - one neural network V(t, x) for ALL dates at once
"""
import numpy as np
import torch
import torch.nn as nn


# ---------- pathwise cash flows ----------
def netted_cashflows(trades_swaps, times, x, hw):
    """Netted cash flow paid on each grid date along each path (bank's view).
    Fixed and float payment dates must be on the grid."""
    times = np.asarray(times)
    idx = {round(t, 10): k for k, t in enumerate(times)}
    CF = np.zeros_like(x)
    for s in trades_swaps:
        sg = s.sign * s.notional
        tl, tf = 1.0 / s.float_freq, 1.0 / s.fixed_freq
        for T in s.fixed_dates:
            if T <= times[-1] + 1e-9:
                CF[:, idx[round(T, 10)]] -= sg * s.fixed_rate * tf
        for T in s.float_dates:
            if T > times[-1] + 1e-9:
                continue
            kr = idx[round(T - tl, 10)]
            L = (1.0 / hw.bond(T - tl, T, x[:, kr]) - 1.0) / tl
            CF[:, idx[round(T, 10)]] += sg * tl * L
    return CF


def future_value_labels(CF, D):
    """Y[:,k] = sum_{j>k} CF_j D_j / D_k  (pathwise discounted future cash flows)."""
    disc = CF * D
    tail = np.cumsum(disc[:, ::-1], axis=1)[:, ::-1]          # sum_{j>=k}
    after = np.concatenate([tail[:, 1:], np.zeros((len(D), 1))], axis=1)
    return after / D


# ---------- polynomial regression per date ----------
def poly_fit_predict(x_tr, Y_tr, x_te, degree):
    n_t = x_tr.shape[1]
    out = np.zeros((len(x_te), n_t))
    scale = x_tr.std() + 1e-12
    for k in range(1, n_t):
        A = np.vander(x_tr[:, k] / scale, degree + 1)
        coef, *_ = np.linalg.lstsq(A, Y_tr[:, k], rcond=None)
        out[:, k] = np.vander(x_te[:, k] / scale, degree + 1) @ coef
    out[:, 0] = Y_tr[:, 0].mean()       # x(0)=0 on every path: plain average
    return out


# ---------- neural network V(t, x) ----------
class ValueNet(nn.Module):
    """One network for every date: a learned embedding of the date (so the value
    can change shape between dates, like separate LSM regressions) is fed with
    the rate state into a shared MLP."""
    def __init__(self, n_dates, emb=16, width=64):
        super().__init__()
        self.emb = nn.Embedding(n_dates, emb)
        self.f = nn.Sequential(nn.Linear(emb + 1, width), nn.SiLU(),
                               nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, k, x):
        return self.f(torch.cat([self.emb(k), x[:, None]], 1)).squeeze(-1)


def nn_fit_predict(times, x_tr, Y_tr, x_te, epochs=60, batch=8192, lr=5e-3, seed=0,
                   x_scale=0.03, y_scale=1e6, steps=None):
    """Train on (date, x) -> noisy label; predict on new paths. If `steps` is
    given, epochs are chosen so the number of optimiser steps is about `steps`."""
    torch.manual_seed(seed); torch.set_num_threads(2)
    n, nT = x_tr.shape
    if steps is not None:
        per_epoch = -(-n * nT // batch)
        epochs = max(5, int(round(steps / per_epoch)))
    K = torch.from_numpy(np.broadcast_to(np.arange(nT), (n, nT)).ravel().copy())
    X = torch.from_numpy((x_tr / x_scale).ravel().astype(np.float32))
    Y = torch.from_numpy((Y_tr / y_scale).ravel().astype(np.float32))
    net = ValueNet(nT)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    total = epochs * (-(-len(X) // batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total)
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            loss = torch.mean((net(K[b], X[b]) - Y[b]) ** 2)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    m = len(x_te)
    Kt = torch.from_numpy(np.broadcast_to(np.arange(nT), (m, nT)).ravel().copy())
    Xt = torch.from_numpy((x_te / x_scale).ravel().astype(np.float32))
    with torch.no_grad():
        pred = net(Kt, Xt).numpy().reshape(m, nT) * y_scale
    pred[:, 0] = Y_tr[:, 0].mean()      # x(0)=0 on every path
    return pred, net
