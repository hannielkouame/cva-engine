# Day 7 - CVA Greeks, hedging and the full XVA stack

## G - CVA Greeks (40,000 paths, central bumps of 1 bp, same random numbers)

Base CVA: $22,863

| key rate | 1Y | 2Y | 5Y | 10Y | 15Y | sum | parallel bump |
|---|---|---|---|---|---|---|---|
| CVA change per +1 bp | $+0.9 | $-8.6 | $-149.9 | $+552.6 | $-352.3 | $+42.8 | $+42.7 |

| CDS tenor | 1Y | 3Y | 5Y | 7Y | 10Y | 15Y | sum | parallel bump |
|---|---|---|---|---|---|---|---|---|
| CS01 per +1 bp | $-9.3 | $-38.2 | $+33.6 | $+47.2 | $-70.6 | $+133.5 | $+96.3 | $+96.3 |

Vega (CVA change for +1 bp of Hull-White sigma): $+272.3

## R - Why the Greeks use the same random numbers

- Parallel +1 bp delta, same random numbers: $+43.2
- Same bump, bumped run on DIFFERENT random numbers: $-276.9
- With independent draws the Monte Carlo noise in CVA (hundreds of $) swamps a 1 bp effect (tens of $); common random numbers cancel it - the same lesson as bump Greeks in the Malliavin project.

## H - Hedging the CVA

Hedge notionals solving  sum_i h_i * Greek_i(instrument) = Greek(CVA)  for 5 key-rate deltas, vega and CS01 (1-5Y and 7-15Y CDS buckets):

| instrument | notional |
|---|---|
| 1Y payer swap | $+0.01M |
| 2Y payer swap | $-0.05M |
| 5Y payer swap | $+0.07M |
| 10Y payer swap | $+0.40M |
| 15Y payer swap | $-0.42M |
| 5Yx5Y payer swaption | $+0.97M |
| 5Y CDS protection | $-0.03M |
| 10Y CDS protection | $+0.15M |

Large-shock test (full revaluation, not Greeks):

| scenario | CVA change | unhedged P&L | hedge P&L | hedged P&L | % of risk removed |
|---|---|---|---|---|---|
| Rates +50 bp | $+3,145 | $-3,145 | $+3,070 | $-76 | 98% |
| Rates -50 bp | $-1,140 | $+1,140 | $-1,131 | $+9 | 99% |
| Bear steepener (5Y +10, 10-15Y +30 bp) | $+5,699 | $-5,699 | $+5,368 | $-331 | 94% |
| Rate vol 100 -> 120 bp | $+5,492 | $-5,492 | $+5,444 | $-48 | 99% |
| Counterparty CDS x 1.5 | $+8,772 | $-8,772 | $+7,915 | $-856 | 90% |
| All together | $+21,049 | $-21,049 | $+15,905 | $-5,144 | 76% |

## X - Full XVA stack (no CSA)

Bank CDS 60 bp (DVA), funding spread 50 bp (FVA), cost of capital 10% (KVA), counterparty risk weight 75% (BBB corporate).

| component | $ | meaning |
|---|---|---|
| Risk-free value | $-185,330 | what the swaps are worth with no default and free funding |
| - CVA | $-22,863 | counterparty may default while owing us |
| + DVA | $13,232 | we may default while owing them |
| - FCA | $-5,631 | we borrow to fund positive exposure (no collateral received) |
| + FBA | $9,517 | negative exposure is a funding benefit |
| - KVA | $-46,872 | shareholders' return on the capital held over the life |
| **All-in value** | **$-237,947** | total XVA = $-52,616 |

Capital at t = 0:

| measure | value |
|---|---|
| SA-CCR EAD, no CSA (add-on $315,273, PFE multiplier 0.75) | $329,800 |
| SA-CCR EAD, with CSA (threshold 0, MTA $100k) | $272,415 |
| Internal-model EAD = 1.4 x Effective EPE (1Y), no CSA | $26,081 |
| CCR capital (8% x 75% x SA-CCR EAD) | $19,788 |
| CVA capital (reduced BA-CVA, RW 3%) | $31,604 |

SA-CCR gives 12.6x the internal-model EAD. The internal model sees that the book starts out of the money and that exposure builds slowly over the first year; the standardised add-on only sees notionals and maturities. This gap is why banks seek internal-model approval.

## Q - Pricing a new 10Y payer swap ($10M) for this client

| | CVA | FCA | KVA | total | as bp on the fixed rate |
|---|---|---|---|---|---|
| Stand-alone (first trade with this client) | $36,977 | $10,466 | $75,435 | $122,878 | 15.3 bp |
| Incremental (added to the existing book) | $32,535 | $9,434 | $65,147 | $107,116 | 13.3 bp |

Par rate 4.508%: quote about 4.641% to this client instead of 4.661% for a new client - the existing book makes the trade cheaper.

Total run time 29 s
