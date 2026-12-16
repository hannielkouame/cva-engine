# Day 5 - Wrong-way risk and neural-network exposure

## Part A - Wrong-way risk

Hazard on each path: lambda = m(t) h_CDS(t) exp(beta x(t)); m(t) keeps the average survival on the CDS curve.
beta = 25 means +100 bp in rates multiplies the hazard by e^0.25 = 1.28.

Independent CVA (Day 4 method, same paths): $22,773

| beta | +100 bp rates -> hazard x | CVA | vs independent | max CDS repricing error |
|---|---|---|---|---|
| -100 | 0.37 | $24,396 | +7.1% | 1.1e-12 |
| -50 | 0.61 | $25,991 | +14.1% | 1.1e-12 |
| -25 | 0.78 | $24,798 | +8.9% | 1.1e-12 |
| +0 | 1.00 | $22,773 | +0.0% | 2.1e-12 |
| +25 | 1.28 | $26,306 | +15.5% | 1.1e-12 |
| +50 | 1.65 | $34,358 | +50.9% | 1.1e-12 |
| +100 | 2.72 | $49,365 | +116.8% | 1.1e-12 |

The book changes direction: corr(value, rates) = +1.00 at 4Y but -1.00 at 11Y. So each sign of beta is wrong-way on one part of the book's life:

| beta | CVA years 0-7.5 | CVA years 7.5-15 |
|---|---|---|
| -100 | $849 | $23,547 |
| -50 | $3,823 | $22,168 |
| -25 | $7,666 | $17,132 |
| +0 | $14,057 | $8,716 |
| +25 | $23,014 | $3,292 |
| +50 | $33,185 | $1,173 |
| +100 | $49,149 | $216 |

Single 10Y payer swap ($10M) - exposure only rises with rates:

| beta | CVA | vs independent |
|---|---|---|
| -100 | $3,632 | -90.2% |
| -50 | $12,181 | -67.0% |
| -25 | $21,954 | -40.6% |
| +0 | $36,952 | +0.0% |
| +25 | $56,127 | +51.9% |
| +50 | $75,858 | +105.3% |
| +100 | $104,661 | +183.2% |

## Part B - Learning future values from cash flows

- N1: labels vs exact value on 20,000 training paths: max |bias| z-score over dates = 0.91; label noise (std) ~ $361,529 vs typical value size $335,879

- N2: trained on 20,000 paths of noisy labels, tested on 50,000 new paths against the exact value

| method | value RMSE | max EE error | CVA | CVA error | fit time |
|---|---|---|---|---|---|
| Exact (closed form, Day 3 engine) | - | - | $22,779 | - | - |
| Polynomial LSM, degree 2 (60 regressions) | $6,559 | $4,703 | $22,546 | -1.02% | 0.1 s |
| Polynomial LSM, degree 3 (60 regressions) | $6,334 | $5,539 | $22,548 | -1.01% | 0.1 s |
| Polynomial LSM, degree 5 (60 regressions) | $8,843 | $5,879 | $22,555 | -0.98% | 0.2 s |
| Neural network V(t,x), one model for all dates | $7,134 | $5,182 | $22,549 | -1.01% | 48.2 s |

- N3: value RMSE vs number of training paths

| training paths | polynomial deg 3 | neural network |
|---|---|---|
| 1,000 | $28,538 | $28,563 |
| 5,000 | $11,162 | $11,974 |
| 20,000 | $6,334 | $7,913 |
