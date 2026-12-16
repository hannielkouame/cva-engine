"""CVA sensitivities (Greeks) by bump-and-revalue with common random numbers.

Rates: key-rate bumps of the zero curve (triangular "hat" functions that sum
to a parallel shift). Credit: one CDS quote at a time, re-bootstrapped.
Vol: Hull-White sigma. The trades' fixed rates stay fixed when markets move.
All revaluations reuse the same normal draws, so bump noise mostly cancels.
"""
import numpy as np

from hull_white import HullWhite
from credit import bootstrap
from xva import cva
from swap import Swap

KEY_TENORS = np.array([1.0, 2.0, 5.0, 10.0, 15.0])


class BumpedCurve:
    """Base curve with zero rates shifted by b(t) = interp(t, tenors, bumps)
    (flat beyond the end tenors). Only P(t) is needed by the exposure engine;
    fwd/dfwd are provided numerically for completeness."""

    def __init__(self, base, tenors, bumps):
        self.base, self.tenors, self.bumps = base, np.asarray(tenors, float), np.asarray(bumps, float)

    def shift(self, t):
        return np.interp(np.asarray(t, float), self.tenors, self.bumps)

    def zero(self, t):
        return self.base.zero(t) + self.shift(t)

    def P(self, t):
        t = np.asarray(t, float)
        return self.base.P(t) * np.exp(-self.shift(t) * t)

    def fwd(self, t, h=1e-5):
        t = np.asarray(t, float)
        return -(np.log(self.P(t + h)) - np.log(self.P(np.maximum(t - h, 0)))) / (t + h - np.maximum(t - h, 0))

    def dfwd(self, t, h=1e-4):
        t = np.asarray(t, float)
        return (self.fwd(t + h) - self.fwd(np.maximum(t - h, 0))) / (t + h - np.maximum(t - h, 0))


def parallel(base, bp):
    return BumpedCurve(base, KEY_TENORS, np.full(len(KEY_TENORS), bp * 1e-4))


def key_rate(base, j, bp=1.0):
    b = np.zeros(len(KEY_TENORS)); b[j] = bp * 1e-4
    return BumpedCurve(base, KEY_TENORS, b)


class CVAPricer:
    """Portfolio CVA as a function of (curve, sigma, CDS quotes), always on the
    SAME normal draws. Trades are fixed objects (their fixed rates do not move)."""

    def __init__(self, swaps, a, times, n_paths, seed, cds_tenors, recovery=0.4):
        self.swaps, self.a, self.times = swaps, a, np.asarray(times)
        self.cds_tenors, self.R = np.asarray(cds_tenors), recovery
        rng = np.random.default_rng(seed)
        nT = len(self.times)
        self.Z1 = rng.standard_normal((n_paths // 2, nT - 1))
        self.Z2 = rng.standard_normal((n_paths // 2, nT - 1))

    def _paths(self, hw):
        """Exact HW simulation from the stored normals (antithetic)."""
        a, s, t = hw.a, hw.sigma, self.times
        n = len(self.Z1)
        x = np.zeros((n, len(t))); I = np.zeros_like(x)
        for k in range(1, len(t)):
            dt = t[k] - t[k - 1]; e = np.exp(-a * dt)
            vx = s * s / (2 * a) * (1 - e * e)
            vi = s * s / (a * a) * (dt - 2 * (1 - e) / a + (1 - e * e) / (2 * a))
            c = s * s / (2 * a * a) * (1 - e) ** 2
            l11 = np.sqrt(vx); l21 = c / l11; l22 = np.sqrt(max(vi - l21 * l21, 0))
            x[:, k] = x[:, k - 1] * e + l11 * self.Z1[:, k - 1]
            I[:, k] = I[:, k - 1] + x[:, k - 1] * (1 - e) / a + l21 * self.Z1[:, k - 1] + l22 * self.Z2[:, k - 1]
        x = np.vstack([x, -x]); I = np.vstack([I, -I])
        D = hw.curve.P(t) * np.exp(-0.5 * hw.V(0.0, t) - I)
        return x, D

    def profile(self, curve, sigma):
        hw = HullWhite(self.a, sigma, curve)
        x, D = self._paths(hw)
        V = sum(s.mtm(hw, self.times, x) for s in self.swaps)
        return (D * np.maximum(V, 0)).mean(0), (D * np.minimum(V, 0)).mean(0)

    def cva(self, curve, sigma, cds_quotes, dEE=None):
        if dEE is None:
            dEE, _ = self.profile(curve, sigma)
        hz = bootstrap(curve, self.cds_tenors, cds_quotes, self.R)
        return cva(self.times, dEE, hz, self.R)


# ---------- hedge instruments ----------
def swap_value(curve, mat, notional=1.0, fixed_rate=None, payer=True):
    """Value of a spot-starting swap whose fixed rate is set on the base curve."""
    s = Swap(notional, fixed_rate, mat, payer=payer)
    return s.value0(curve)


def cds_value(curve, quotes, tenors, T, contract_spread, recovery, notional=1.0):
    """Protection BUYER's value of a T-year CDS paying `contract_spread`."""
    from credit import _cds_legs
    hz = bootstrap(curve, tenors, quotes, recovery)
    ann, prot = _cds_legs(curve, hz, T, recovery)
    return notional * (prot - contract_spread * ann), ann
