import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from curve import demo_curve
from hull_white import HullWhite
from credit import bootstrap
from xva import cva
from swap import Swap
from wwr import path_survival, cva_wwr
from neural_exposure import netted_cashflows, future_value_labels, poly_fit_predict, nn_fit_predict
import cvaengine

curve = demo_curve(); hw = HullWhite(0.03, 0.01, curve)
NSS = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
T = np.round(np.linspace(0, 10, 41), 10)
hz = bootstrap(curve, [1, 5, 10.0], [0.008, 0.014, 0.017], 0.4)
par = Swap(1, 0, 10).par_rate(curve)
swap = Swap(1e7, par, 10.0)
eng = cvaengine.Engine(0.03, 0.01, NSS, T.tolist(), [dict(notional=1e7, fixed_rate=par, maturity=10.0, payer=True, start=0.0)])
x, D = hw.simulate(T, 20_000, seed=8)
V = eng.value_paths(x)


def test_calibrated_survival_reprices_cds():
    S, _ = path_survival(T, x, hz, 50.0)
    assert np.max(np.abs(S.mean(0) - hz.survival(T))) < 1e-9


def test_beta_zero_is_independent_cva():
    S, _ = path_survival(T, x, hz, 0.0)
    ind = cva(T, (D * np.maximum(V, 0)).mean(0), hz, 0.4)
    assert np.isclose(cva_wwr(T, V, D, S, 0.4), ind, rtol=1e-10)


def test_wrong_way_raises_and_right_way_lowers_payer_cva():
    c = {b: cva_wwr(T, V, D, path_survival(T, x, hz, b)[0], 0.4) for b in (-50, 0, 50)}
    assert c[-50] < c[0] < c[50]


def test_labels_are_unbiased():
    Y = future_value_labels(netted_cashflows([swap], T, x, hw), D)
    k = 12
    d = Y[:, k] - V[:, k]
    assert abs(d.mean()) < 4 * d.std() / np.sqrt(len(d))


def test_labels_sum_cash_flows_to_value_today():
    Y = future_value_labels(netted_cashflows([swap], T, x, hw), D)
    assert abs(Y[:, 0].mean() - swap.value0(curve)) < 4 * Y[:, 0].std() / np.sqrt(len(Y))


def test_polynomial_regression_recovers_value():
    Y = future_value_labels(netted_cashflows([swap], T, x, hw), D)
    p = poly_fit_predict(x, Y, x, 3)
    k = 12
    assert np.sqrt(np.mean((p[:, k] - V[:, k]) ** 2)) < 0.1 * V[:, k].std()


def test_neural_network_learns_something():
    Y = future_value_labels(netted_cashflows([swap], T, x[:2000], hw), D[:2000])
    p, _ = nn_fit_predict(T, x[:2000], Y, x[:2000], steps=300)
    k = 12
    assert np.corrcoef(p[:, k], V[:2000, k])[0, 1] > 0.95
