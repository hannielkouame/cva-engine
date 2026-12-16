"""Regulatory capital and the cost-of-funding / cost-of-capital adjustments.

SA-CCR (Basel CRE52, interest-rate asset class, one currency = one hedging set)
BA-CVA reduced form (Basel MAR50) for CVA capital
FVA  = FCA - FBA (symmetric funding spread on uncollateralised exposure)
KVA  = cost of capital x expected future capital
"""
import numpy as np

ALPHA = 1.4
SF_IR = 0.005


def supervisory_duration(S, E):
    S, E = max(S, 0.0), max(E, 0.0)
    return (np.exp(-0.05 * S) - np.exp(-0.05 * E)) / 0.05


def sa_ccr_addon(trades, t=0.0, margined=False, mpor_days=10):
    """IR add-on for trades still alive at time t (dates measured from t)."""
    D = np.zeros(3)                                   # maturity buckets <1Y, 1-5Y, >5Y
    for tr in trades:
        E = tr["maturity"] - t
        if E <= 1e-9:
            continue
        S = max(tr.get("start", 0.0) - t, 0.0)
        d = tr["notional"] * supervisory_duration(S, E)
        delta = 1.0 if tr.get("payer", True) else -1.0      # payer = long rates
        M = E
        mf = 1.5 * np.sqrt(max(mpor_days, 10) / 250) if margined else np.sqrt(min(max(M, 10 / 250), 1.0))
        b = 0 if E < 1 else (1 if E <= 5 else 2)
        D[b] += delta * d * mf
    EN = np.sqrt(D[0]**2 + D[1]**2 + D[2]**2 + 1.4 * D[0] * D[1] + 1.4 * D[1] * D[2] + 0.6 * D[0] * D[2])
    return SF_IR * EN, D


def sa_ccr_ead(trades, V, collateral=0.0, margined=False, threshold=0.0, mta=0.0, mpor_days=10, t=0.0, nica=0.0):
    """collateral = variation margin held (C); nica = net independent collateral (initial margin)."""
    addon, buckets = sa_ccr_addon(trades, t, margined, mpor_days)
    vc = V - collateral
    rc = max(vc, threshold + mta - nica, 0.0) if margined else max(vc, 0.0)
    mult = 1.0 if addon == 0 else min(1.0, 0.05 + 0.95 * np.exp(vc / (2 * 0.95 * addon)))
    return dict(EAD=ALPHA * (rc + mult * addon), RC=rc, AddOn=addon, multiplier=mult, buckets=buckets)


def effective_maturity(trades, t=0.0):
    """Notional-weighted remaining maturity (used by BA-CVA)."""
    alive = [tr for tr in trades if tr["maturity"] > t + 1e-9]
    if not alive:
        return 0.0
    w = np.array([tr["notional"] for tr in alive])
    m = np.array([tr["maturity"] - t for tr in alive])
    return float(np.sum(w * m) / np.sum(w))


def ba_cva_capital(ead, M, rw=0.03, ds=0.65):
    """Reduced BA-CVA for a single counterparty: K = DS * RW * M * EAD * DF / alpha."""
    if M <= 0:
        return 0.0
    df = (1 - np.exp(-0.05 * M)) / (0.05 * M)
    return ds * rw * M * ead * df / ALPHA


def fva(times, dEE, dENE, surv_cp, surv_own, funding_spread):
    """FCA (cost of funding positive exposure) and FBA (benefit on negative)."""
    times = np.asarray(times)
    dt = np.diff(times)
    w = 0.5 * (surv_cp[1:] * surv_own[1:] + surv_cp[:-1] * surv_own[:-1]) * dt
    fca = funding_spread * np.sum(0.5 * (dEE[1:] + dEE[:-1]) * w)
    fba = funding_spread * np.sum(-0.5 * (dENE[1:] + dENE[:-1]) * w)
    return fca, fba


def kva(times, capital, discount, surv_cp, cost_of_capital=0.10):
    """Cost of holding expected capital K(t) until the trades mature or the counterparty defaults."""
    times = np.asarray(times)
    dt = np.diff(times)
    f = capital * discount * surv_cp
    return cost_of_capital * np.sum(0.5 * (f[1:] + f[:-1]) * dt)
