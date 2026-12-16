# Counterparty Credit Risk & XVA Engine

[![tests](https://github.com/hannielkouame/cva-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/hannielkouame/cva-engine/actions/workflows/tests.yml)

Exposure, CVA and the full XVA stack for a netted portfolio of interest-rate swaps under a
**Hull-White** model. C++17 exposure engine with a Python interface (pybind11), validation against
closed-form benchmarks, 51 automated tests, and an **interactive app**.

🖥️ **Try it:** [interactive app](https://hanniel-cva-engine.streamlit.app) — edit the trades, change the counterparty's CDS spread,
turn collateral on, add wrong-way risk, and watch exposure and CVA update.
📄 **Full write-up:** [`report/validation_report.pdf`](report/validation_report.pdf) (11 pages)

![App](figures/app_screenshot.png)

## Key results

Five swaps facing one BBB-type counterparty (CDS 80–180 bp, recovery 40%):

| | |
|---|---|
| CVA / DVA / bilateral CVA | $22.9k / $13.2k / $9.6k |
| Netting benefit | 79% less exposure |
| Zero-threshold CSA (10-day margin period) | CVA −89% |
| Wrong-way risk (β = 50) on a payer swap | CVA ×2.05, same CDS curve |
| Full XVA (CVA, DVA, FCA, FBA, KVA) | −$52.6k; **KVA is 2× the CVA** |
| SA-CCR vs internal-model EAD | 12.6× higher |
| CVA hedge (5 swaps + swaption + 2 CDS) | removes 90–99% of single-factor shocks, 76% of a joint shock |

- **Exposure = swaption.** The discounted expected positive value of a swap is a payer swaption
  (Proposition 1 in the report), so the engine is checked against Jamshidian's closed form:
  within 0.35% at every date and strike, and single-swap CVA within 0.11% of a swaption strip.
- **Incremental CVA can be negative.** A 15-year receiver has $37k of stand-alone CVA but *reduces*
  the portfolio's CVA by $30k because it offsets the book.
- **The margin period of risk sets the floor.** Doubling it from 10 to 20 days raises exposure by
  1.42 ≈ √2. Reading exposure on payment dates triples collateralised CVA (cash-flow spikes of the
  classical model, documented in the report).
- **Wrong-way risk depends on the book's life.** The portfolio is payer-like for 7 years and
  receiver-like after, so *both* directions of rate/credit dependence raise its CVA.
- **Machine learning, honestly.** A neural network learning future values from simulated cash flows
  matches Longstaff-Schwartz regression (−1.0% CVA error for both) but doesn't beat it in a
  one-factor model. Networks pay off when the state is high-dimensional.
- **CVA Greeks need common random numbers.** With fresh random numbers the 1 bp rate delta comes
  out as −$277 instead of +$43 (wrong sign) — the same lesson as bump Greeks in my
  [Malliavin project](https://github.com/hannielkouame/malliavin-greeks).
- **Pricing a new trade.** A new 10Y swap costs 15.3 bp of XVA for a new client but 13.3 bp for this
  one, thanks to netting with the existing book.

![Exposure](figures/d3_exposure_profile.png)
![Hedge](figures/d7_hedge.png)

## How it works

1. **Rates.** One-factor Hull-White fitted exactly to today's curve, simulated *exactly*
   (joint Gaussian steps for the rate and its integral, no discretisation error).
2. **Exposure.** Every swap is revalued on every path and date with the closed-form Hull-White bond
   price, then netted. EE, ENE, PFE 95%, EPE, Basel Effective EPE.
3. **Default.** Piecewise-constant hazard bootstrapped from the counterparty's CDS curve.
4. **CVA / DVA** from discounted exposure and default probabilities.
5. **Collateral.** Two-way CSA with threshold, minimum transfer amount and margin period of risk.
6. **Wrong-way risk.** Hazard linked to the rate factor, recalibrated so the CDS curve is still
   repriced exactly.
7. **Regression of future values** (polynomial LSM vs neural network) from noisy cash-flow labels.
8. **Greeks and hedging.** Key-rate deltas, CS01 by tenor, vega; an 8-instrument hedge tested with
   full revaluation under large shocks.
9. **XVA and capital.** FVA (FCA/FBA), KVA, SA-CCR (CRE52) and reduced BA-CVA.

## Project structure

```
cpp/engine.hpp, bindings.cpp   C++ exposure engine (simulation, valuation, statistics)
python/curve.py                Nelson-Siegel-Svensson yield curve
python/hull_white.py           Hull-White: closed forms + exact simulation
python/swap.py, swaption.py    Swap valuation on paths; Jamshidian swaption
python/portfolio.py            Netting set and exposure statistics
python/credit.py               CDS bootstrap
python/xva.py                  CVA, DVA, collateral
python/wwr.py                  Wrong-way risk
python/neural_exposure.py      LSM and neural-network regression of future values
python/sensitivities.py        CVA Greeks (key-rate bumps, common random numbers)
python/regcap.py               SA-CCR, BA-CVA, FVA, KVA
python/app_engine.py           Pipeline used by the app
day1_hull_white.py ... day7_desk.py   One script per stage; results/ and figures/ are their outputs
app.py                         Streamlit app
tests/                         51 pytest tests
report/validation_report.pdf   Validation report
```

## Run it

```bash
pip install -r requirements.txt pybind11 matplotlib torch pytest
python setup.py build_ext --inplace   # C++ engine (optional: the app falls back to NumPy)
pytest tests                          # 51 tests
streamlit run app.py                  # interactive app
python day4_cva.py                    # any stage, e.g. CVA and collateral
```

## Limitations

One-factor rates (no curve twists), synthetic but realistic curve and CDS data, single curve and
currency, classical collateral model (no initial margin), parametric wrong-way risk, independent
defaults in bilateral CVA, simplified KVA capital projection. Details in the report.

---
Hanniel Kouamé · MMF, University of Toronto
