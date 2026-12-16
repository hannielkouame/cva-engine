"""Closed-form European swaption under Hull-White (Jamshidian decomposition).

Used as an independent benchmark: the expected positive exposure of a swap
at a future date T0 is exactly a payer swaption expiring at T0, so matching
this formula validates the simulated distribution of future swap values.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def zcb_put(hw, T, S, X):
    """Put expiring T on a zero-coupon bond maturing S, strike X (unit notional)."""
    c, a, s = hw.curve, hw.a, hw.sigma
    sp = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a)) * hw.B(T, S)
    h = np.log(c.P(S) / (c.P(T) * X)) / sp + 0.5 * sp
    return X * c.P(T) * norm.cdf(-h + sp) - c.P(S) * norm.cdf(-h)


def zcb_call(hw, T, S, X):
    c, a, s = hw.curve, hw.a, hw.sigma
    sp = s * np.sqrt((1 - np.exp(-2 * a * T)) / (2 * a)) * hw.B(T, S)
    h = np.log(c.P(S) / (c.P(T) * X)) / sp + 0.5 * sp
    return c.P(S) * norm.cdf(h) - X * c.P(T) * norm.cdf(h - sp)


def swaption_jamshidian(hw, T0, fixed_dates, K, payer=True, notional=1.0, taus=None):
    """European swaption on a swap whose float leg is worth 1 - P(T0, T_n) at T0
    and whose remaining fixed coupons are paid on `fixed_dates` with accrual
    fractions `taus` (default: gaps between T0 and the dates)."""
    fixed_dates = np.asarray(fixed_dates, float)
    tau = (np.diff(np.concatenate([[T0], fixed_dates])) if taus is None
           else np.asarray(taus, float).copy())
    c = K * tau
    c[-1] += 1.0

    def f(x):
        return np.sum(c * hw.bond(T0, fixed_dates, x)) - 1.0

    x_star = brentq(f, -1.0, 1.0)
    X = hw.bond(T0, fixed_dates, x_star)
    if payer:       # payer swaption = put on the coupon bond
        val = np.sum(c * zcb_put(hw, T0, fixed_dates, X))
    else:
        val = np.sum(c * zcb_call(hw, T0, fixed_dates, X))
    return notional * val
