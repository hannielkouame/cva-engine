# Day 2 - Swap valuation under Hull-White

10Y payer swap, notional $10,000,000, fixed semi-annual, float quarterly; 100,000 paths, quarterly grid

10Y par swap rate: 4.5080%

Valuing 2 swaps x 100,000 paths x 41 dates: 1.05 s

## S1 - Value today

- Par swap: closed form $0.00, simulation $0.00
- Off-market (+50 bp): closed form $-402,386.88, simulation $-402,386.88

## S2 - Martingale test on the off-market swap

| t | E[D V(t)] + paid cash flows | V(0) | difference | z-score |
|---|---|---|---|---|
| 1.0 | $-402,322 | $-402,387 | $+65 | +0.03 |
| 2.5 | $-402,314 | $-402,387 | $+73 | +0.03 |
| 5.0 | $-402,951 | $-402,387 | $-565 | -0.25 |
| 7.5 | $-402,959 | $-402,387 | $-572 | -0.43 |
| 9.75 | $-402,494 | $-402,387 | $-107 | -0.60 |

## S3 - Discounted expected positive value = payer swaption (Jamshidian)

| t | MC E[D max(V(t),0)] | Jamshidian | rel. error | z-score |
|---|---|---|---|---|
| 1.0 | $287,226 | $287,609 | -0.133% | -0.33 |
| 3.0 | $398,279 | $397,758 | +0.131% | +0.35 |
| 5.0 | $353,142 | $351,977 | +0.331% | +0.90 |
| 7.0 | $235,504 | $234,966 | +0.229% | +0.63 |
| 9.0 | $83,381 | $83,217 | +0.197% | +0.55 |

## S4 - 5Y-into-5Y payer swaption, forward swap rate 4.8779%

| strike | Monte Carlo | Jamshidian | z-score |
|---|---|---|---|
| 2.878% | $769,127 | $769,189 | -0.04 |
| 3.878% | $494,526 | $494,013 | +0.35 |
| 4.378% | $380,034 | $379,076 | +0.72 |
| 4.878% | $282,735 | $281,505 | +1.05 |
| 5.378% | $203,016 | $201,778 | +1.24 |
| 5.878% | $140,261 | $139,266 | +1.20 |
| 6.878% | $59,143 | $58,736 | +0.78 |
