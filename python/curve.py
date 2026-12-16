"""Zero-coupon yield curve (Nelson-Siegel-Svensson).

All rates are continuously compounded, times in years.
Gives z(t), P(0,t), the instantaneous forward f(0,t) and its derivative
df/dt, which Hull-White needs for theta(t).
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares


def _h(t, tau):
    """(1 - e^{-t/tau}) / (t/tau), with the t -> 0 limit equal to 1."""
    t = np.asarray(t, dtype=float)
    u = t / tau
    out = np.ones_like(u)
    m = u > 1e-10
    out[m] = (1.0 - np.exp(-u[m])) / u[m]
    return out


@dataclass
class NSSCurve:
    b0: float
    b1: float
    b2: float
    b3: float
    tau1: float
    tau2: float

    # zero rate
    def zero(self, t):
        t = np.asarray(t, dtype=float)
        e1, e2 = np.exp(-t / self.tau1), np.exp(-t / self.tau2)
        h1, h2 = _h(t, self.tau1), _h(t, self.tau2)
        return self.b0 + self.b1 * h1 + self.b2 * (h1 - e1) + self.b3 * (h2 - e2)

    # discount factor P(0,t)
    def P(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    # instantaneous forward f(0,t) = -d ln P / dt
    def fwd(self, t):
        t = np.asarray(t, dtype=float)
        u1, u2 = t / self.tau1, t / self.tau2
        e1, e2 = np.exp(-u1), np.exp(-u2)
        return self.b0 + self.b1 * e1 + self.b2 * u1 * e1 + self.b3 * u2 * e2

    # df(0,t)/dt
    def dfwd(self, t):
        t = np.asarray(t, dtype=float)
        u1, u2 = t / self.tau1, t / self.tau2
        e1, e2 = np.exp(-u1), np.exp(-u2)
        return (-self.b1 / self.tau1 * e1
                + self.b2 / self.tau1 * e1 * (1 - u1)
                + self.b3 / self.tau2 * e2 * (1 - u2))

    # integral of f(0,s) ds from 0 to t  ( = -ln P(0,t) )
    def int_fwd(self, t):
        return self.zero(t) * np.asarray(t, dtype=float)

    @classmethod
    def fit(cls, maturities, zero_rates, x0=None):
        """Least-squares fit of NSS to observed zero rates."""
        m, z = np.asarray(maturities, float), np.asarray(zero_rates, float)
        if x0 is None:
            x0 = [z[-1], z[0] - z[-1], 0.0, 0.0, 1.5, 8.0]

        def resid(p):
            return cls(*p).zero(m) - z

        lb = [-0.1, -0.2, -0.3, -0.3, 0.05, 0.5]
        ub = [0.2, 0.2, 0.3, 0.3, 10.0, 40.0]
        sol = least_squares(resid, x0, bounds=(lb, ub))
        return cls(*sol.x), float(np.sqrt(np.mean(sol.fun ** 2)))


def demo_curve():
    """Synthetic, realistic curve used until real data is loaded
    (short end ~3.7%, mild hump, long end ~4.4%)."""
    return NSSCurve(b0=0.046, b1=-0.009, b2=-0.012, b3=0.008, tau1=1.5, tau2=9.0)
