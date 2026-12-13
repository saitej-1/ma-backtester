# ^NSEI moving-average crossover

Data: 3669 daily closes, 2012-01-03 to 2026-12-11.
Parameters chosen on data up to 2022-06-24: fast 20, slow 50.
Cost: 10 basis points each time the position changes.

| Metric | Training | Test (unseen) | Buy and hold (test) |
|---|---|---|---|
| Total return | 150.2% | 29.1% | 65.0% |
| CAGR | 9.4% | 6.0% | 12.1% |
| Sharpe (rf=0) | 0.86 | 0.64 | 0.96 |
| Max drawdown | -21.1% | -11.6% | -15.8% |
| Trades | 23 | 11 | - |
| Win rate | 56.5% | 45.5% | - |

![equity curve](equity.png)
