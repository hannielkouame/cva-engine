"""Default probabilities from CDS spreads.

Piecewise-constant hazard rate bootstrapped from a CDS term structure
(quarterly premium with accrual on default, protection paid at default),
discounting on the risk-free curve.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq


@dataclass
class HazardCurve:
    knots: np.ndarray      # right ends of hazard pieces (years)
    lam: np.ndarray        # hazard on each piece

    def cum_hazard(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        H = np.zeros_like(t)
        left = 0.0
        for k, l in zip(self.knots, self.lam):
            H += l * np.clip(t - left, 0.0, k - left)
            left = k
        H += self.lam[-1] * np.clip(t - left, 0.0, None)   # flat extrapolation
        return H

    def survival(self, t):
        out = np.exp(-self.cum_hazard(t))
        return out if np.ndim(t) else float(out[0])


def _cds_legs(curve, hz, T, recovery, freq=4, n_sub=8):
    """Risky annuity (incl. accrual on default) and protection leg for maturity T."""
    pay = np.arange(1, int(round(T * freq)) + 1) / freq
    prev = np.concatenate([[0.0], pay[:-1]])
    tau = pay - prev
    S_pay = hz.survival(pay)
    ann = np.sum(tau * curve.P(pay) * S_pay)
    prot = 0.0
    for a, b in zip(prev, pay):                  # fine sub-grid for default timing
        g = np.linspace(a, b, n_sub + 1)
        S = hz.survival(g)
        mid = 0.5 * (g[1:] + g[:-1])
        dPD = S[:-1] - S[1:]
        prot += np.sum(curve.P(mid) * dPD)
        ann += np.sum((mid - a) * curve.P(mid) * dPD)       # accrued premium at default
    return ann, (1 - recovery) * prot


def cds_par_spread(curve, hz, T, recovery):
    ann, prot = _cds_legs(curve, hz, T, recovery)
    return prot / ann


def bootstrap(curve, maturities, spreads, recovery=0.4):
    """Hazard pieces such that every quoted CDS reprices to par."""
    knots, lams = [], []
    for T, s in zip(maturities, spreads):
        def f(l):
            hz = HazardCurve(np.array(knots + [T]), np.array(lams + [l]))
            return cds_par_spread(curve, hz, T, recovery) - s
        lams.append(brentq(f, 1e-8, 5.0))
        knots.append(T)
    return HazardCurve(np.array(knots), np.array(lams))
