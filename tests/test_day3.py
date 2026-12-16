import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from curve import demo_curve
from hull_white import HullWhite
from portfolio import demo_portfolio, to_swaps, engine_trades, epe_metrics
from swap import Swap
from swaption import swaption_jamshidian
import cvaengine

curve = demo_curve()
hw = HullWhite(0.03, 0.01, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
TIMES = np.round(np.linspace(0, 15, 61), 10)
trades = demo_portfolio(curve)
eng = cvaengine.Engine(0.03, 0.01, NSS, TIMES.tolist(), engine_trades(trades))


def test_cpp_value_matches_python():
    x, _ = hw.simulate(TIMES, 500, seed=2)
    Vp = sum(s.mtm(hw, TIMES, x) for s in to_swaps(trades))
    assert np.abs(eng.value_paths(x) - Vp).max() < 1e-6


def test_cpp_value_today_matches_closed_form():
    v0 = sum(s.value0(curve) for s in to_swaps(trades))
    r = eng.run(1000, 1, 0.95, False)
    assert np.isclose(r["mean_V"][0], v0)


def test_offsetting_trades_have_no_exposure():
    t = dict(notional=1e7, fixed_rate=0.045, maturity=10.0, start=0.0)
    e = cvaengine.Engine(0.03, 0.01, NSS, TIMES.tolist(), [dict(t, payer=True), dict(t, payer=False)])
    r = e.run(2000, 3, 0.95, False)
    assert np.abs(r["EE"]).max() < 1e-6 and r["EE_gross"].max() > 1e5


def test_pfe_above_ee_and_netting_reduces_exposure():
    r = eng.run(20000, 4, 0.95, False)
    # PFE 95% can sit below EE when the portfolio is positive on < 5% of paths
    # (rare but large exposures), so only check it where exposure is common
    busy = r["EE"] > 0.2 * r["EE"].max()
    assert np.all(r["PFE"][busy] >= r["EE"][busy])
    assert np.all(r["EE"] <= r["EE_gross"] + 1e-6)


def test_single_swap_ee_is_swaption():
    par = Swap(1, 0, 10).par_rate(curve)
    e = cvaengine.Engine(0.03, 0.01, NSS, TIMES.tolist(),
                         [dict(notional=1.0, fixed_rate=par, maturity=10.0, payer=True, start=0.0)])
    r = e.run(100_000, 6, 0.95, False)
    k = int(np.argmin(abs(TIMES - 5)))
    cf = swaption_jamshidian(hw, 5.0, np.arange(5.5, 10.01, 0.5), par)
    assert abs(r["dEE"][k] / cf - 1) < 0.01


def test_effective_epe_at_least_epe():
    r = eng.run(5000, 7, 0.95, False)
    m = epe_metrics(TIMES, r["EE"])
    assert m["EffEPE_1y"] >= m["EPE_1y"] - 1e-9
