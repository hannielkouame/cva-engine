# Day 1 - Hull-White results

a = 0.03, sigma = 0.01, 100,000 paths (antithetic), quarterly grid to 30Y

Simulation time: 0.52 s

## C1 - Monte Carlo discount factors vs curve

| T | P(0,T) curve | MC | error (bp of price) | z-score |
|---|---|---|---|---|
| 1 | 0.963439 | 0.963439 | -0.00 | -0.01 |
| 2 | 0.926200 | 0.926200 | -0.00 | -0.00 |
| 5 | 0.810987 | 0.810992 | +0.05 | +0.03 |
| 10 | 0.637210 | 0.637245 | +0.35 | +0.10 |
| 20 | 0.392445 | 0.392521 | +0.76 | +0.14 |
| 30 | 0.244297 | 0.244366 | +0.69 | +0.11 |

## C2 - Closed-form bond inside the simulation: E[D(0,t) P(t,T)] = P(0,T)

| t | T | P(0,T) | MC | z-score |
|---|---|---|---|---|
| 1 | 5 | 0.810987 | 0.810981 | -0.05 |
| 5 | 10 | 0.637210 | 0.637241 | +0.10 |
| 10 | 30 | 0.244297 | 0.244442 | +0.31 |
| 20 | 30 | 0.244297 | 0.244442 | +0.25 |

## C3 - Short-rate mean and standard deviation

| t | mean analytic | mean MC | stdev analytic | stdev MC |
|---|---|---|---|---|
| 1 | 3.8116% | 3.8116% | 0.9852% | 0.9820% |
| 5 | 4.7880% | 4.7880% | 2.0784% | 2.0824% |
| 10 | 5.2545% | 5.2545% | 2.7422% | 2.7475% |
| 30 | 6.6516% | 6.6516% | 3.7298% | 3.7233% |

## C4 - Independent Euler scheme (daily steps, 10Y)

- P(0,10): curve 0.637210, Euler 0.637690 (z = +1.02)
- mean r(10): analytic 5.2545%, Euler 5.2587%
- Euler time 1.7 s for 50,000 paths vs exact scheme 0.52 s for 100,000 paths on 120 dates
