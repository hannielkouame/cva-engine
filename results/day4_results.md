# Day 4 - CVA, DVA and collateral

## K1 - Counterparty CDS bootstrap (recovery 40%)

| maturity | quote (bp) | repriced (bp) | hazard on piece | credit triangle s/(1-R) | cumulative PD |
|---|---|---|---|---|---|
| 1Y | 80 | 80.0000 | 1.3271% | 1.3333% | 1.32% |
| 3Y | 110 | 110.0000 | 2.0951% | 1.8333% | 5.37% |
| 5Y | 140 | 140.0000 | 3.2034% | 2.3333% | 11.24% |
| 7Y | 155 | 155.0000 | 3.3771% | 2.5833% | 17.04% |
| 10Y | 170 | 170.0000 | 3.6844% | 2.8333% | 25.72% |
| 15Y | 180 | 180.0000 | 3.6067% | 3.0000% | 37.98% |

## K2 - Single 10Y payer swap ($10M): CVA two ways

- Simulation engine (400k paths): $36,868
- Semi-analytic swaption strip (Jamshidian at every quarter): $36,910
- Relative difference: -0.114%
- As a running spread on the swap: 4.6 bp per year

## K3 - Portfolio CVA (60,000 paths on 301 dates, 4.2 s)

- Portfolio value today (risk-free): $-185,330
- CVA (counterparty default): $22,862
- DVA (bank's own default, CDS 60 bp): $13,249
- Bilateral CVA = CVA - DVA: $9,614
- CS01 (CVA change for +1 bp on every CDS quote): $96
- Risky value of the portfolio = $-185,330 - $22,862 + $13,249 = $-194,944

## K4 - Incremental vs stand-alone CVA (200,000 paths, same random numbers)

| trade | stand-alone CVA | incremental CVA (added last) |
|---|---|---|
| 10Y payer | $36,920 | $+4,209 |
| 5Y receiver | $9,620 | $-8,819 |
| 7Y payer +25bp | $10,112 | $+7,948 |
| 3Y-into-7Y payer | $15,124 | $+8,468 |
| 15Y receiver -10bp | $37,051 | $-30,008 |
| **Sum** | $108,826 | $-18,203 |
| **Portfolio** | | $22,745 |

## K5 - Collateral (two-way CSA), exposure read 1 month after each payment date

| CSA terms | CVA | vs no CSA | peak EE | peak PFE 95% |
|---|---|---|---|---|
| No CSA | $23,142 | +0% | $343,514 | $1,338,044 |
| Threshold $1M, MTA $100k, MPoR 10d | $22,079 | -5% | $303,579 | $1,028,553 |
| Threshold $0, MTA $100k, MPoR 10d | $3,047 | -87% | $35,772 | $121,003 |
| Threshold $0, MTA $0, MPoR 10d | $2,647 | -89% | $28,641 | $117,144 |
| Threshold $0, MTA $0, MPoR 20d | $3,736 | -84% | $40,768 | $167,472 |

Cash-flow spikes: read ON the payment dates, the same zero-threshold CSA gives CVA $8,115 and peak EE $189,068. In the classical model both parties keep paying trade flows during the margin period while collateral still reflects the pre-payment value, so EE spikes on dates where the bank pays net. Refined models (Andersen-Pykhtin-Sokol) treat this explicitly.
