import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from curve import NSSCurve, demo_curve
from hull_white import HullWhite

curve = demo_curve()
hw = HullWhite(0.03, 0.01, curve)
TIMES = np.linspace(0, 10, 41)
x, D = hw.simulate(TIMES, 40_000, seed=3)


def test_forward_is_derivative_of_log_discount():
    t, h = np.array([0.5, 2.0, 10.0]), 1e-5
    num = -(np.log(curve.P(t + h)) - np.log(curve.P(t - h))) / (2 * h)
    assert np.allclose(num, curve.fwd(t), atol=1e-8)


def test_dfwd_matches_finite_difference():
    t, h = np.array([0.5, 2.0, 10.0]), 1e-5
    num = (curve.fwd(t + h) - curve.fwd(t - h)) / (2 * h)
    assert np.allclose(num, curve.dfwd(t), atol=1e-7)


def test_bond_at_time_zero_is_curve():
    assert np.isclose(hw.bond(0.0, 7.0, 0.0), curve.P(7.0))


def test_bond_at_maturity_is_one():
    assert np.allclose(hw.bond(4.0, 4.0, np.array([-0.02, 0.0, 0.03])), 1.0)


def test_mc_reprices_curve():
    for T in [1.0, 5.0, 10.0]:
        k = int(np.argmin(abs(TIMES - T)))
        se = D[:, k].std() / np.sqrt(len(D))
        assert abs(D[:, k].mean() - curve.P(T)) < 4 * se


def test_bond_formula_is_martingale_consistent():
    k = int(np.argmin(abs(TIMES - 5.0)))
    v = D[:, k] * hw.bond(5.0, 10.0, x[:, k])
    assert abs(v.mean() - curve.P(10.0)) < 4 * v.std() / np.sqrt(len(v))


def test_short_rate_variance():
    k = int(np.argmin(abs(TIMES - 5.0)))
    r = hw.short_rate(TIMES, x)[:, k]
    assert abs(r.var() / hw.var_r(5.0) - 1) < 0.03


def test_nss_fit_recovers_curve():
    m = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    fitted, rmse = NSSCurve.fit(m, curve.zero(m))
    assert rmse < 1e-5
