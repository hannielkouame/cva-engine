import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
from curve import demo_curve
from swap import Swap
from sensitivities import BumpedCurve, KEY_TENORS, parallel, key_rate, CVAPricer
from regcap import supervisory_duration, sa_ccr_addon, sa_ccr_ead, ba_cva_capital, fva

base = demo_curve()
T = np.linspace(0, 20, 81)


def test_key_rate_bumps_sum_to_parallel():
    tot = sum(key_rate(base, j, 1).shift(T) for j in range(len(KEY_TENORS)))
    assert np.allclose(tot, parallel(base, 1).shift(T))


def test_bumped_curve_discount_factor():
    c = parallel(base, 100)
    assert np.allclose(c.P(T), base.P(T) * np.exp(-0.01 * T))


def test_swap_dv01_sign():
    s = Swap(1e6, Swap(1, 0, 10).par_rate(base), 10.0, payer=True)
    assert s.value0(parallel(base, 1)) > 0 > s.value0(parallel(base, -1))


def test_supervisory_duration():
    assert np.isclose(supervisory_duration(0, 10), (1 - np.exp(-0.5)) / 0.05)


def test_sa_ccr_single_swap_by_hand():
    tr = [dict(notional=1e7, maturity=10.0, payer=True, start=0.0)]
    addon, _ = sa_ccr_addon(tr)
    assert np.isclose(addon, 0.005 * 1e7 * (1 - np.exp(-0.5)) / 0.05)
    r = sa_ccr_ead(tr, V=0.0)
    assert np.isclose(r["EAD"], 1.4 * addon)


def test_sa_ccr_offsetting_trades_cancel():
    tr = [dict(notional=1e7, maturity=10.0, payer=True), dict(notional=1e7, maturity=10.0, payer=False)]
    assert sa_ccr_addon(tr)[0] < 1e-9


def test_margin_lowers_sa_ccr():
    tr = [dict(notional=1e7, maturity=10.0, payer=True)]
    assert sa_ccr_ead(tr, 0.0, margined=True)["EAD"] < sa_ccr_ead(tr, 0.0)["EAD"]


def test_ba_cva_by_hand():
    M, ead = 5.0, 1e6
    df = (1 - np.exp(-0.25)) / 0.25
    assert np.isclose(ba_cva_capital(ead, M, rw=0.03, ds=0.65), 0.65 * 0.03 * M * ead * df / 1.4)


def test_fva_zero_spread():
    t = np.linspace(0, 5, 21)
    assert fva(t, np.ones(21), -np.ones(21), np.ones(21), np.ones(21), 0.0) == (0.0, 0.0)


def test_common_random_numbers_delta_is_stable():
    par = Swap(1, 0, 5).par_rate(base)
    tq = np.round(np.linspace(0, 5, 21), 10)
    cds_t, cds_q = np.array([1, 5.0]), np.array([0.01, 0.015])
    deltas = []
    for seed in (1, 2):
        p = CVAPricer([Swap(1e7, par, 5.0)], 0.03, tq, 4000, seed, cds_t)
        deltas.append(p.cva(parallel(base, 1), 0.01, cds_q) - p.cva(base, 0.01, cds_q))
    assert np.sign(deltas[0]) == np.sign(deltas[1]) and abs(deltas[0] / deltas[1] - 1) < 0.3
