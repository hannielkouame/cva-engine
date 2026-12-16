import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from curve import demo_curve
from hull_white import HullWhite
from credit import bootstrap, cds_par_spread, HazardCurve
from xva import cva, collateral_balance, collateralised_exposure
from swap import Swap
from swaption import swaption_jamshidian
import cvaengine

curve = demo_curve()
hw = HullWhite(0.03, 0.01, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
T = np.array([1, 3, 5, 10.0]); S = np.array([80, 110, 140, 170]) * 1e-4
hz = bootstrap(curve, T, S, 0.4)


def test_bootstrap_reprices_every_quote():
    for t, s in zip(T, S):
        assert abs(cds_par_spread(curve, hz, t, 0.4) - s) < 1e-9


def test_flat_spread_close_to_credit_triangle():
    flat = bootstrap(curve, [5.0], [0.01], 0.4)
    assert abs(flat.lam[0] - 0.01 / 0.6) / (0.01 / 0.6) < 0.02


def test_survival_is_decreasing():
    s = hz.survival(np.linspace(0, 20, 50))
    assert np.all(np.diff(s) < 0) and np.isclose(s[0], 1.0)


def test_cva_increases_with_spread():
    times = np.linspace(0, 10, 41); dEE = np.full(41, 1e5)
    up = bootstrap(curve, T, S + 1e-3, 0.4)
    assert cva(times, dEE, up, 0.4) > cva(times, dEE, hz, 0.4) > 0


def test_cva_flat_exposure_closed_form():
    flat = HazardCurve(np.array([50.0]), np.array([0.02]))
    times = np.linspace(0, 10, 401)
    assert np.isclose(cva(times, np.full(401, 1e6), flat, 0.4), 0.6 * 1e6 * (1 - np.exp(-0.2)))


def test_single_swap_cva_matches_swaption_strip():
    TQ = np.round(np.linspace(0, 10, 41), 10)
    par = Swap(1, 0, 10).par_rate(curve)
    e = cvaengine.Engine(0.03, 0.01, NSS, TQ.tolist(),
                         [dict(notional=1.0, fixed_rate=par, maturity=10.0, payer=True, start=0.0)])
    r = e.run(100_000, 3, 0.95, False)
    strip = np.zeros_like(TQ)
    for k, t in enumerate(TQ[1:-1], 1):
        rem = np.arange(0.5, 10.01, 0.5); rem = rem[rem > t + 1e-9]
        strip[k] = swaption_jamshidian(hw, t, rem, par, taus=np.full(len(rem), 0.5))
    assert abs(cva(TQ, r["dEE"], hz, 0.4) / cva(TQ, strip, hz, 0.4) - 1) < 0.01


def test_full_collateral_with_no_lag_removes_exposure():
    V = np.random.default_rng(0).normal(0, 1e6, (1000, 5))
    e = collateralised_exposure(V, V, np.ones_like(V), 0.0)
    assert np.allclose(e["EE"], 0.0)


def test_threshold_and_mta():
    c = collateral_balance(np.array([5e5, 1.2e6, 2e6, -3e6]), 1e6, mta=3e5)
    assert np.allclose(c, [0.0, 0.0, 1e6, -2e6])
