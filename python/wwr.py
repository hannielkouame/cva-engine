"""Wrong-way risk: counterparty hazard rate driven by interest rates.

On each path the hazard over step k is
    lambda_k = m_k * h_k * exp(beta * x(t_{k-1}))
where h_k is the CDS-implied hazard, x the Hull-White state (rate deviation)
and m_k a deterministic multiplier solved step by step so that the AVERAGE
path survival still reprices the counterparty's CDS curve exactly.
beta > 0: the counterparty gets riskier when rates rise. With a payer-heavy
book (exposure grows when rates rise) that is wrong-way risk.
"""
import numpy as np
from scipy.optimize import brentq


def path_survival(times, x, hazard, beta):
    """Survival matrix (n_paths, n_times) calibrated to `hazard` on average."""
    times = np.asarray(times)
    H = hazard.cum_hazard(times)
    n, nT = x.shape
    S = np.ones((n, nT))
    target = np.exp(-H)
    mults = np.ones(nT)
    for k in range(1, nT):
        base = H[k] - H[k - 1]                       # integral of h over the step
        shock = np.exp(beta * x[:, k - 1])
        prev = S[:, k - 1]

        def f(m):
            return np.mean(prev * np.exp(-m * base * shock)) - target[k]

        m = 1.0 if beta == 0 else brentq(f, 1e-6, 50.0)
        mults[k] = m
        S[:, k] = prev * np.exp(-m * base * shock)
    return S, mults


def cva_wwr(times, V, D, S, recovery):
    """(1-R) E[ sum_k  avg(D V+) over step  *  (S_{k-1} - S_k) ] on each path."""
    dpos = D * np.maximum(V, 0.0)
    avg = 0.5 * (dpos[:, 1:] + dpos[:, :-1])
    dPD = S[:, :-1] - S[:, 1:]
    return (1 - recovery) * np.mean(np.sum(avg * dPD, axis=1))
