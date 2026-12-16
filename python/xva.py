"""CVA / DVA from exposure profiles, and collateral (CSA) modelling.

Unilateral CVA under independence of exposure and default:
    CVA = (1 - R) * sum_i  dEE(t_i*) * [S(t_{i-1}) - S(t_i)]
with dEE(t) = E[D(0,t) max(V(t),0)] (discounted expected exposure),
dEE(t_i*) taken as the trapezoid average over each period.
"""
import numpy as np


def cva(times, dEE, hazard, recovery):
    times, dEE = np.asarray(times), np.asarray(dEE)
    S = hazard.survival(times)
    dPD = S[:-1] - S[1:]
    return (1 - recovery) * np.sum(0.5 * (dEE[1:] + dEE[:-1]) * dPD)


def dva(times, dENE, hazard_own, recovery_own):
    """Benefit from the bank's own default, reported as a positive number."""
    return cva(times, -np.asarray(dENE), hazard_own, recovery_own)


def cva_contributions(times, dEE, hazard, recovery):
    """CVA contribution of each period (for plotting where the risk sits)."""
    times, dEE = np.asarray(times), np.asarray(dEE)
    S = hazard.survival(times)
    return (1 - recovery) * 0.5 * (dEE[1:] + dEE[:-1]) * (S[:-1] - S[1:])


def collateral_balance(V_lag, threshold, mta=0.0, two_way=True):
    """Collateral held at t, called on the value observed one margin period
    earlier (V_lag). Counterparty posts above +threshold; with two_way the
    bank posts below -threshold. Calls smaller than the minimum transfer
    amount (MTA) are not made."""
    call_in = np.maximum(V_lag - threshold, 0.0)
    call_in = np.where(call_in >= mta, call_in, 0.0)
    if not two_way:
        return call_in
    call_out = np.maximum(-V_lag - threshold, 0.0)
    call_out = np.where(call_out >= mta, call_out, 0.0)
    return call_in - call_out


def collateralised_exposure(V, V_lag, D, threshold, mta=0.0, two_way=True):
    """dEE and dENE after collateral: exposure = max(V - C, 0)."""
    C = collateral_balance(V_lag, threshold, mta, two_way)
    net = V - C
    return dict(EE=np.maximum(net, 0).mean(0), dEE=(D * np.maximum(net, 0)).mean(0),
                dENE=(D * np.minimum(net, 0)).mean(0),
                PFE=np.maximum(np.quantile(net, 0.95, axis=0, method="lower"), 0.0))
