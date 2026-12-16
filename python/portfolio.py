"""Netting set used throughout the project: five swaps with one corporate
counterparty, plus exposure statistics shared by the Python and C++ paths."""
import numpy as np
from swap import Swap


def demo_portfolio(curve):
    """Five USD swaps facing one counterparty (fixed rates set off today's curve)."""
    par = lambda mat, start=0.0: Swap(1.0, 0.0, mat, start=start).par_rate(curve)
    return [
        dict(name="10Y payer",          notional=10e6, fixed_rate=par(10),          maturity=10, payer=True),
        dict(name="5Y receiver",        notional=15e6, fixed_rate=par(5),           maturity=5,  payer=False),
        dict(name="7Y payer +25bp",     notional=8e6,  fixed_rate=par(7) + 0.0025,  maturity=7,  payer=True),
        dict(name="3Y-into-7Y payer",   notional=5e6,  fixed_rate=par(10, 3.0),     maturity=10, payer=True, start=3.0),
        dict(name="15Y receiver -10bp", notional=6e6,  fixed_rate=par(15) - 0.0010, maturity=15, payer=False),
    ]


def to_swaps(trades):
    return [Swap(t["notional"], t["fixed_rate"], t["maturity"], payer=t.get("payer", True),
                 start=t.get("start", 0.0)) for t in trades]


def engine_trades(trades):
    keep = ("notional", "fixed_rate", "maturity", "payer", "start")
    return [{k: (float(v) if k != "payer" else bool(v)) for k, v in t.items() if k in keep} for t in trades]


def exposure_stats(V, D, q=0.95):
    """EE, ENE, PFE_q and discounted EE from a netted value matrix (paths x dates)."""
    pos = np.maximum(V, 0.0)
    return dict(EE=pos.mean(0), ENE=np.minimum(V, 0).mean(0),
                PFE=np.maximum(np.quantile(V, q, axis=0, method="lower"), 0.0),
                dEE=(D * pos).mean(0), dENE=(D * np.minimum(V, 0)).mean(0))


def epe_metrics(times, EE, horizon=1.0):
    """Basel-style EPE and Effective EPE over `horizon`, plus lifetime EPE."""
    times, EE = np.asarray(times), np.asarray(EE)
    m = times <= horizon + 1e-9
    t, e = times[m], EE[m]
    eff = np.maximum.accumulate(e)
    w = np.diff(t)
    epe = np.sum(e[1:] * w) / horizon
    eff_epe = np.sum(eff[1:] * w) / horizon
    life = np.sum(EE[1:] * np.diff(times)) / times[-1]
    return dict(EPE_1y=epe, EffEPE_1y=eff_epe, EPE_life=life)
