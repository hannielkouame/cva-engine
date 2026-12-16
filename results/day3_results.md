# Day 3 - Netted exposure, C++ engine

Portfolio (one counterparty):

- 10Y payer: $10M at 4.508%
- 5Y receiver: $15M at 4.214%
- 7Y payer +25bp: $8M at 4.618%
- 3Y-into-7Y payer: $5M at 4.783%
- 15Y receiver -10bp: $6M at 4.517%

## X1 - C++ vs Python simulation (same normals)

- max |x difference| = 0.00e+00, max |discount factor difference| = 8.88e-16

## X2 - C++ vs Python portfolio value (same paths)

- max |difference| = $1.68e-08 on values up to $2,698,540

## X3 - Speed, 100,000 paths x 61 dates x 5 swaps

- Python (NumPy, vectorised): 1.88 s
- C++ (single core): 1.13 s
- speed-up: 1.7x
- EE at 5Y: Python $337,748, C++ $337,506 (different random numbers)

## X4 - Exposure profile (200,000 paths, 2.2 s)

- Portfolio value today: $-185,330
- Peak EE: $335,775 at 5.00Y
- Peak PFE 95%: $1,308,620 at 5.00Y
- EPE (1Y): $18,549; Effective EPE (1Y, Basel): $18,549
- Lifetime EPE: $121,859
- Netting benefit (time-averaged EE, netted vs trade-by-trade): 78.9%

| t | EE | PFE 95% | ENE | EE without netting |
|---|---|---|---|---|
| 0.25 | $2,787 | $13,358 | $-161,966 | $466,874 |
| 1 | $35,510 | $225,384 | $-196,513 | $847,120 |
| 2 | $104,754 | $514,452 | $-231,027 | $1,100,938 |
| 3 | $191,955 | $842,779 | $-269,653 | $1,202,352 |
| 5 | $335,775 | $1,308,620 | $-264,006 | $1,045,158 |
| 7 | $44,815 | $242,353 | $-63,082 | $737,253 |
| 10 | $182,451 | $968,530 | $-383,608 | $182,451 |
| 12 | $122,477 | $648,106 | $-271,339 | $122,477 |
| 14.75 | $54,162 | $128,724 | $-3,341 | $54,162 |

## X5 - C++ single-swap discounted EE vs Jamshidian

| t | C++ | Jamshidian | rel. error |
|---|---|---|---|
| 2 | $371,306 | $371,361 | -0.015% |
| 5 | $351,809 | $351,977 | -0.048% |
| 8 | $162,043 | $162,093 | -0.031% |
