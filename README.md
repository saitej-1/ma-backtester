# ma-backtester

A moving-average crossover backtester on real market data. One command downloads prices, cleans them, runs the backtest and writes a report.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python backtest.py                      # NIFTY 50
.venv/bin/python backtest.py --ticker RELIANCE.NS --cost-bps 15
.venv/bin/python test_backtest.py
```

## Strategy

Hold the asset when the fast moving average is above the slow one, otherwise hold cash. The fast/slow pair is picked by Sharpe ratio on the first 70% of the history, then scored once on the last 30%.

## Result on NIFTY 50 (2012 to December 2026)

**The strategy did not beat buy and hold on unseen data.** It had a smaller worst fall, but earned less and had a lower Sharpe ratio. Full numbers: [results/report.md](results/report.md).

![equity curve](results/equity.png)

## What the code guards against

- **Look-ahead bias:** a signal from today's close is only held from the next day, and a test checks it.
- **Tuning on the test data:** parameters come from the training period only, and a test checks it.
- **Free trading:** every position change pays a cost.

## Limits

- Assumes a trade can be made at the same close that produced the signal.
- No slippage, taxes or interest on cash. Sharpe uses a zero risk-free rate.
- One asset, long or cash, one train/test split (no walk-forward).
- NIFTY 50 is an index and cannot be bought directly, and it excludes dividends.
- Data comes from Yahoo Finance through `yfinance`, which is unofficial.
