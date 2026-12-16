import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from curve import demo_curve
from hull_white import HullWhite
from swap import Swap
from swaption import swaption_jamshidian, zcb_put, zcb_call

curve = demo_curve()
hw = HullWhite(0.03, 0.01, curve)
TIMES = np.round(np.linspace(0, 5, 21), 10)
x, D = hw.simulate(TIMES, 40_000, seed=5)


def test_par_swap_is_worth_zero():
    par = Swap(1e6, 0.0, 5.0).par_rate(curve)
    assert abs(Swap(1e6, par, 5.0).value0(curve)) < 1e-6


def test_simulated_value_today_matches_closed_form():
    s = Swap(1e6, 0.05, 5.0)
    V = s.mtm(hw, TIMES, x)
    assert np.allclose(V[:, 0], s.value0(curve))


def test_payer_plus_receiver_is_zero():
    p, r = Swap(1e6, 0.045, 5.0, payer=True), Swap(1e6, 0.045, 5.0, payer=False)
    assert np.allclose(p.mtm(hw, TIMES, x) + r.mtm(hw, TIMES, x), 0.0)


def test_value_is_zero_at_maturity():
    V = Swap(1e6, 0.045, 5.0).mtm(hw, TIMES, x)
    assert np.allclose(V[:, -1], 0.0)


def test_martingale():
    s = Swap(1e6, 0.05, 5.0)
    V = s.mtm(hw, TIMES, x)
    k = 12  # t = 3
    pv = D[:, k] * V[:, k]
    lhs = pv.mean() + s.pv0_cashflows_until(curve, TIMES[k])
    assert abs(lhs - s.value0(curve)) < 4 * pv.std() / np.sqrt(len(pv))


def test_zcb_put_call_parity():
    T, S, X = 2.0, 7.0, 0.85
    lhs = zcb_call(hw, T, S, X) - zcb_put(hw, T, S, X)
    assert np.isclose(lhs, curve.P(S) - X * curve.P(T))


def test_swaption_matches_monte_carlo():
    s = Swap(1.0, 0.048, 10.0, start=5.0)
    pay = D[:, -1] * np.maximum(s.mtm(hw, TIMES, x)[:, -1], 0)
    cf = swaption_jamshidian(hw, 5.0, s.fixed_dates, 0.048)
    assert abs(pay.mean() - cf) < 4 * pay.std() / np.sqrt(len(pay))
