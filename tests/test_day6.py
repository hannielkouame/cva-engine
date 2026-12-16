import sys
from pathlib import Path
from dataclasses import replace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python")); sys.path.insert(0, str(ROOT))
import app_engine
from app_engine import Inputs, run

TR = (("10Y payer", 10e6, True, 0, 10, 0), ("5Y receiver", 15e6, False, 0, 5, 0))
BASE = Inputs(trades=TR, n_paths=4000)


def test_runs_and_returns_sane_numbers():
    r = run(BASE)
    assert r["CVA"] > 0 and r["DVA"] > 0 and r["PFE"].max() >= r["EE"].max()


def test_collateral_lowers_cva():
    assert run(replace(BASE, csa=True))["CVA"] < 0.5 * run(BASE)["CVA"]


def test_higher_spread_higher_cva():
    assert run(replace(BASE, cds5_bp=300))["CVA"] > run(BASE)["CVA"]


def test_numpy_and_cpp_engines_agree():
    if not app_engine.HAVE_CPP:
        return
    r_cpp = run(BASE)
    app_engine.HAVE_CPP = False
    try:
        r_np = run(BASE)
    finally:
        app_engine.HAVE_CPP = True
    assert np.isclose(r_cpp["CVA"], r_np["CVA"], rtol=1e-9)


def test_bad_trades_are_rejected():
    try:
        run(replace(BASE, trades=(("bad", 1e6, True, 5, 3, 0),)))
        assert False
    except ValueError:
        pass
