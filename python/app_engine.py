"""One function that runs the whole pipeline for the interactive app:
curve -> Hull-White paths -> netted portfolio values -> collateral ->
CDS-implied default probabilities (optionally wrong-way) -> CVA, DVA.

Uses the C++ engine when it is compiled, the NumPy engine otherwise.
"""
from dataclasses import dataclass, replace
import time
import numpy as np

from curve import demo_curve
from hull_white import HullWhite
from swap import Swap
from credit import bootstrap
from xva import cva, collateral_balance
from wwr import path_survival, cva_wwr

try:
    import cvaengine
    HAVE_CPP = True
except ImportError:          # app still works without the compiled module
    HAVE_CPP = False

CDS_TENORS = np.array([1, 3, 5, 7, 10, 15, 20, 30.0])
CDS_SHAPE = np.array([80, 110, 140, 155, 170, 180, 185, 190]) / 140.0   # relative to the 5Y quote


@dataclass(frozen=True)
class Inputs:
    trades: tuple                 # tuples (name, notional, payer, start, maturity, spread_bp)
    a: float = 0.03
    sigma_bp: float = 100.0
    curve_shift_bp: float = 0.0
    cds5_bp: float = 140.0
    recovery: float = 0.40
    own_cds_bp: float = 60.0
    csa: bool = False
    threshold: float = 0.0
    mta: float = 0.0
    mpor_days: int = 10
    beta: float = 0.0
    n_paths: int = 10_000
    seed: int = 7
    horizon: float = 0.0          # 0 = longest trade (fixed in incremental runs to keep the same paths)


def _curve(shift_bp):
    c = demo_curve()
    return replace(c, b0=c.b0 + shift_bp * 1e-4)


def build_trades(inp, curve):
    out = []
    for name, notional, payer, start, mat, spread in inp.trades:
        start = round(float(start) * 4) / 4
        mat = round(float(mat) * 4) / 4
        if mat <= start or notional <= 0:
            continue
        par = Swap(1.0, 0.0, mat, start=start).par_rate(curve)
        out.append(dict(name=str(name), notional=float(notional), payer=bool(payer), start=start,
                        maturity=mat, fixed_rate=par + float(spread) * 1e-4))
    return out


def run(inp: Inputs):
    t_start = time.time()
    curve = _curve(inp.curve_shift_bp)
    sigma = inp.sigma_bp * 1e-4
    hw = HullWhite(inp.a, sigma, curve)
    trades = build_trades(inp, curve)
    if not trades:
        raise ValueError("Add at least one trade with maturity after its start date.")
    H = max(max(t["maturity"] for t in trades), inp.horizon)
    TQ = np.round(np.arange(0, H + 1e-9, 0.25), 10)
    TE = np.round(np.concatenate([[0.0], TQ[:-1] + 1 / 12]), 10)    # exposure dates (off payment dates)
    mpor = inp.mpor_days / 252
    lag = np.round(np.maximum(TE[1:] - mpor, 0.0), 10)
    G = np.unique(np.concatenate([TQ, TE, lag]))
    ie = np.searchsorted(G, TE)
    il = np.concatenate([[ie[0]], np.searchsorted(G, lag)])

    x, D = hw.simulate(G, inp.n_paths, seed=inp.seed)
    swaps = [Swap(t["notional"], t["fixed_rate"], t["maturity"], payer=t["payer"], start=t["start"]) for t in trades]
    if HAVE_CPP:
        nss = [curve.b0, curve.b1, curve.b2, curve.b3, curve.tau1, curve.tau2]
        eng = cvaengine.Engine(inp.a, sigma, nss, G.tolist(),
                               [{k: t[k] for k in ("notional", "fixed_rate", "maturity", "payer", "start")} for t in trades])
        V = eng.value_paths(x)
        engine = "C++"
    else:
        V = sum(s.mtm(hw, G, x) for s in swaps)
        engine = "NumPy"

    VE, DE, xE = V[:, ie], D[:, ie], x[:, ie]
    C = collateral_balance(V[:, il], inp.threshold, inp.mta) if inp.csa else 0.0
    net = VE - C

    hz = bootstrap(curve, CDS_TENORS, inp.cds5_bp * 1e-4 * CDS_SHAPE, inp.recovery)
    hz_own = bootstrap(curve, [30.0], [inp.own_cds_bp * 1e-4], inp.recovery)

    pos, neg = np.maximum(net, 0), np.minimum(net, 0)
    dEE, dENE = (DE * pos).mean(0), (DE * neg).mean(0)
    cva_ind = cva(TE, dEE, hz, inp.recovery)
    if inp.beta != 0:
        S, _ = path_survival(TE, xE, hz, inp.beta)
        cva_val = cva_wwr(TE, net, DE, S, inp.recovery)
    else:
        cva_val = cva_ind
    dva_val = cva(TE, -dENE, hz_own, inp.recovery)
    # uncollateralised reference
    dEE_nocsa = (DE * np.maximum(VE, 0)).mean(0)
    cva_nocsa = cva(TE, dEE_nocsa, hz, inp.recovery)

    Sv = hz.survival(TE)
    contrib = (1 - inp.recovery) * 0.5 * (dEE[1:] + dEE[:-1]) * (Sv[:-1] - Sv[1:])
    if inp.beta != 0 and cva_ind > 0:
        contrib = contrib * cva_val / cva_ind          # scale for display

    v0 = sum(s.value0(curve) for s in swaps)
    annuity = sum(t["notional"] * Swap(1, 0, t["maturity"], start=t["start"]).annuity0(curve) for t in trades)
    return dict(
        engine=engine, seconds=time.time() - t_start, trades=trades, times=TE,
        EE=pos.mean(0), ENE=neg.mean(0),
        PFE=np.maximum(np.quantile(net, 0.95, axis=0, method="lower"), 0),
        EE_nocsa=np.maximum(VE, 0).mean(0),
        value_today=v0, CVA=cva_val, CVA_independent=cva_ind, CVA_nocsa=cva_nocsa,
        DVA=dva_val, BCVA=cva_val - dva_val,
        CVA_bp=1e4 * cva_val / annuity if annuity > 0 else np.nan,
        contrib=contrib, pd_times=np.linspace(0, H, 121),
        pd=1 - hz.survival(np.linspace(0, H, 121)),
        fan=np.percentile(VE, [5, 25, 50, 75, 95], axis=0),
    )


def incremental_cva(inp: Inputs):
    """CVA added by each trade given the others (same random numbers)."""
    trades = build_trades(inp, _curve(inp.curve_shift_bp))
    inp = replace(inp, horizon=max(t["maturity"] for t in trades))
    full = run(inp)["CVA"]
    out = []
    for i, t in enumerate(inp.trades):
        rest = tuple(tr for j, tr in enumerate(inp.trades) if j != i)
        alone = run(replace(inp, trades=(t,)))["CVA"]
        without = run(replace(inp, trades=rest))["CVA"] if rest else 0.0
        out.append((t[0], alone, full - without))
    return full, out
