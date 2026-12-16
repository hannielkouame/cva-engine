"""One-factor Hull-White model, fitted exactly to today's curve.

    dr(t) = (theta(t) - a r(t)) dt + sigma dW(t)

We use the standard shifted form (Brigo-Mercurio):
    r(t) = x(t) + alpha(t),   dx = -a x dt + sigma dW,   x(0) = 0
    alpha(t) = f(0,t) + sigma^2/(2a^2) (1 - e^{-a t})^2

x and its integral I(t) = int_0^t x(s) ds are jointly Gaussian, so we
simulate them EXACTLY on any time grid (no discretisation bias). The
discount factor along a path is then
    D(0,t) = exp(-int_0^t r) = P(0,t) exp(-V(0,t)/2 - I(t)).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class HullWhite:
    a: float          # mean reversion speed
    sigma: float      # short-rate volatility (absolute, e.g. 0.01 = 100 bp)
    curve: object     # anything with P(t), fwd(t), dfwd(t)

    # ---------- closed forms ----------
    def B(self, t, T):
        return (1.0 - np.exp(-self.a * (np.asarray(T) - np.asarray(t)))) / self.a

    def V(self, t, T):
        """Variance of int_t^T x(s) ds given x(t)."""
        a, s = self.a, self.sigma
        tau = np.asarray(T, float) - np.asarray(t, float)
        return s * s / (a * a) * (tau + 2.0 / a * np.exp(-a * tau)
                                  - 0.5 / a * np.exp(-2.0 * a * tau) - 1.5 / a)

    def alpha(self, t):
        a, s = self.a, self.sigma
        return self.curve.fwd(t) + s * s / (2 * a * a) * (1 - np.exp(-a * np.asarray(t))) ** 2

    def theta(self, t):
        a, s = self.a, self.sigma
        t = np.asarray(t, float)
        return (self.curve.dfwd(t) + a * self.curve.fwd(t)
                + s * s / (2 * a) * (1 - np.exp(-2 * a * t)))

    def bond(self, t, T, x_t):
        """Zero-coupon bond P(t,T) given the state x(t) (vectorised in x_t)."""
        c = self.curve
        lnA = (np.log(c.P(T) / c.P(t))
               + 0.5 * (self.V(t, T) - self.V(0.0, T) + self.V(0.0, t)))
        return np.exp(lnA - self.B(t, T) * x_t)

    def mean_r(self, t):
        return self.alpha(t)

    def var_r(self, t):
        a, s = self.a, self.sigma
        return s * s / (2 * a) * (1 - np.exp(-2 * a * np.asarray(t)))

    # ---------- exact simulation ----------
    def simulate(self, times, n_paths, seed=0, antithetic=True):
        """Return x (n_paths, n_times) and D (n_paths, n_times) on `times`
        (times must start at 0)."""
        times = np.asarray(times, float)
        assert times[0] == 0.0
        a, s = self.a, self.sigma
        rng = np.random.default_rng(seed)
        n_half = n_paths // 2 if antithetic else n_paths
        nT = len(times)
        x = np.zeros((n_half, nT))
        I = np.zeros((n_half, nT))
        for k in range(1, nT):
            dt = times[k] - times[k - 1]
            e = np.exp(-a * dt)
            v_x = s * s / (2 * a) * (1 - e * e)
            v_i = s * s / (a * a) * (dt - 2 * (1 - e) / a + (1 - e * e) / (2 * a))
            c_xi = s * s / (2 * a * a) * (1 - e) ** 2
            # Cholesky of the 2x2 covariance
            l11 = np.sqrt(v_x)
            l21 = c_xi / l11
            l22 = np.sqrt(max(v_i - l21 * l21, 0.0))
            z1 = rng.standard_normal(n_half)
            z2 = rng.standard_normal(n_half)
            x[:, k] = x[:, k - 1] * e + l11 * z1
            I[:, k] = I[:, k - 1] + x[:, k - 1] * (1 - e) / a + l21 * z1 + l22 * z2
        if antithetic:              # x and I are linear in the normals
            x = np.vstack([x, -x])
            I = np.vstack([I, -I])
        D = self.curve.P(times) * np.exp(-0.5 * self.V(0.0, times) - I)
        return x, D

    def short_rate(self, times, x):
        return x + self.alpha(np.asarray(times))[None, :]

    # ---------- independent check: plain Euler on r with theta(t) ----------
    def simulate_euler(self, T, n_steps, n_paths, seed=1):
        """Euler scheme on dr = (theta - a r)dt + sigma dW, discount by
        trapezoid. Independent of the shifted-x construction, used only
        to cross-check it. Returns (r_T, D_T)."""
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        r = np.full(n_paths, float(self.curve.fwd(0.0)))
        integral = np.zeros(n_paths)
        for k in range(n_steps):
            t = k * dt
            r_new = r + (self.theta(t) - self.a * r) * dt + self.sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
            integral += 0.5 * (r + r_new) * dt
            r = r_new
        return r, np.exp(-integral)
