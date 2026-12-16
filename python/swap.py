"""Vanilla interest-rate swap valued inside the Hull-White simulation.

Single-curve setup (discount and projection on the same curve).
Fixed leg: rate K, frequency fixed_freq.  Float leg: frequency float_freq,
each coupon fixed at the start of its period: L = (1/P(t_{i-1}, t_i) - 1)/tau.
Payer swap = receive float, pay fixed.  Values are AFTER any cash flow paid
at the valuation date (standard exposure convention).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Swap:
    notional: float
    fixed_rate: float
    maturity: float
    payer: bool = True            # True = pay fixed / receive float
    fixed_freq: int = 2
    float_freq: int = 4
    start: float = 0.0
    fixed_dates: np.ndarray = field(init=False)
    float_dates: np.ndarray = field(init=False)

    def __post_init__(self):
        nf = int(round((self.maturity - self.start) * self.fixed_freq))
        nl = int(round((self.maturity - self.start) * self.float_freq))
        self.fixed_dates = self.start + np.arange(1, nf + 1) / self.fixed_freq
        self.float_dates = self.start + np.arange(1, nl + 1) / self.float_freq

    @property
    def sign(self):
        return 1.0 if self.payer else -1.0

    # ---------- today (closed form) ----------
    def annuity0(self, curve):
        return np.sum(curve.P(self.fixed_dates)) / self.fixed_freq

    def par_rate(self, curve):
        return (curve.P(self.start) - curve.P(self.maturity)) / self.annuity0(curve)

    def value0(self, curve):
        flt = curve.P(self.start) - curve.P(self.maturity)
        fix = self.fixed_rate * self.annuity0(curve)
        return self.sign * self.notional * (flt - fix)

    # ---------- along simulated paths ----------
    def mtm(self, hw, times, x):
        """Mark-to-market on every path and grid date. Grid must contain all
        float reset dates. Returns array (n_paths, n_times); zero after maturity."""
        times = np.asarray(times, float)
        idx = {round(t, 10): k for k, t in enumerate(times)}
        resets = np.concatenate([[self.start], self.float_dates[:-1]])
        for d in resets:
            if d <= times[-1] + 1e-10 and round(d, 10) not in idx:
                raise ValueError(f"reset date {d} not on the simulation grid")
        tau_l, tau_f = 1.0 / self.float_freq, 1.0 / self.fixed_freq
        V = np.zeros_like(x)
        eps = 1e-10
        for k, t in enumerate(times):
            if t >= self.maturity - eps:
                break
            xt = x[:, k]
            # fixed leg: remaining coupons
            fd = self.fixed_dates[self.fixed_dates > t + eps]
            fix = self.fixed_rate * tau_f * sum(hw.bond(t, T, xt) for T in fd)
            if t < self.start - eps:            # forward-starting swap
                flt = hw.bond(t, self.start, xt) - hw.bond(t, self.maturity, xt)
            else:
                i = int(np.searchsorted(self.float_dates, t + eps))  # next payment
                t_pay = self.float_dates[i]
                t_reset = resets[i]
                if abs(t - t_reset) < eps:
                    flt = 1.0 - hw.bond(t, self.maturity, xt)
                else:
                    kr = idx[round(t_reset, 10)]
                    L = (1.0 / hw.bond(t_reset, t_pay, x[:, kr]) - 1.0) / tau_l
                    flt = hw.bond(t, t_pay, xt) * (1 + tau_l * L) - hw.bond(t, self.maturity, xt)
            V[:, k] = self.sign * self.notional * (flt - fix)
        return V

    def pv0_cashflows_until(self, curve, t):
        """Today's value of the cash flows paid in (0, t] (used to check
        the martingale property of the simulated MtM)."""
        eps = 1e-10
        fd = self.fixed_dates[self.fixed_dates <= t + eps]
        fix = self.fixed_rate / self.fixed_freq * np.sum(curve.P(fd))
        ld = self.float_dates[self.float_dates <= t + eps]
        starts = ld - 1.0 / self.float_freq
        flt = np.sum(curve.P(starts) - curve.P(ld))
        return self.sign * self.notional * (flt - fix)
