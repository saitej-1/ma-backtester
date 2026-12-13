"""Moving-average crossover backtester: download, clean, backtest, report.

    python backtest.py --ticker ^NSEI
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

FAST = (10, 20, 50)
SLOW = (50, 100, 200)
TRAIN_SHARE = 0.7
DAYS = 252  # trading days per year


def download(ticker, start, end):
    data = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if data.empty:
        raise SystemExit(f"No data for {ticker!r}. Check the symbol and your connection.")
    close = data["Close"]
    return close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close


def clean(close):
    """Sorted, one row per date, positive prices only."""
    close = close.sort_index()
    close = close[~close.index.duplicated(keep="last")].dropna()
    return close[close > 0]


def backtest(close, fast, slow, cost):
    """Long when the fast average is above the slow one, otherwise in cash.

    The signal from today's close is held from tomorrow (shift), so a day's
    return never uses that day's own price to decide the position.
    """
    signal = close.rolling(fast).mean() > close.rolling(slow).mean()
    position = signal.astype(float).shift(1, fill_value=0.0)
    turnover = position.diff().abs().fillna(position)
    returns = position * close.pct_change().fillna(0.0) - turnover * cost
    return returns, position


def trade_returns(returns, position):
    """One compounded return per holding period, including entry and exit costs."""
    held = position > 0
    exit_day = ~held & held.shift(1, fill_value=False)
    trade_id = (held & ~held.shift(1, fill_value=False)).cumsum()
    trade_id = trade_id.where(held, trade_id.where(exit_day))
    return (1 + returns).groupby(trade_id).prod() - 1


def metrics(returns, position=None):
    equity = (1 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)  # the starting capital counts as a peak
    std = returns.std()
    out = {
        "Total return": equity.iloc[-1] - 1,
        "CAGR": equity.iloc[-1] ** (DAYS / len(returns)) - 1,
        "Sharpe (rf=0)": returns.mean() / std * np.sqrt(DAYS) if std > 0 else 0.0,
        "Max drawdown": (equity / peak - 1).min(),
    }
    if position is not None:
        trades = trade_returns(returns, position)
        out["Trades"] = len(trades)
        out["Win rate"] = (trades > 0).mean() if len(trades) else 0.0
    return out


def choose_parameters(close, split, cost):
    """Pick the pair with the best Sharpe using only data before the split date."""
    train = close[:split]
    pairs = [(f, s) for f in FAST for s in SLOW if f < s]
    return max(pairs, key=lambda p: metrics(backtest(train, *p, cost)[0])["Sharpe (rf=0)"])


def fmt(name, value):
    if value is None:
        return "-"
    if name == "Trades":
        return str(int(value))
    return f"{value:.2f}" if name.startswith("Sharpe") else f"{value:.1%}"


def table(columns):
    names = list(next(iter(columns.values())))
    lines = ["| Metric | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(fmt(n, c.get(n)) for c in columns.values()) + " |")
    return "\n".join(lines)


def run(close, cost):
    """Choose on the first part of history, score on the rest."""
    if len(close) < max(SLOW) * 3:
        raise SystemExit(f"Need at least {max(SLOW) * 3} trading days, got {len(close)}.")
    cut = int(len(close) * TRAIN_SHARE)
    split = close.index[cut - 1]
    fast, slow = choose_parameters(close, split, cost)
    returns, position = backtest(close, fast, slow, cost)
    hold = close.pct_change().fillna(0.0)
    test = slice(close.index[cut], None)
    test_hold = hold[test].copy()
    test_hold.iloc[0] -= cost  # buy once at the start of the test period
    test_position = position[test]
    test_returns = returns[test].copy()
    if test_position.iloc[0] > 0:
        test_returns.iloc[0] -= cost * (position.iloc[cut - 1] > 0)  # same entry cost as buy and hold
    return {
        "fast": fast,
        "slow": slow,
        "split": split,
        "train": metrics(returns[:split], position[:split]),
        "test": metrics(test_returns, test_position),
        "hold": metrics(test_hold),
        "curves": pd.DataFrame({"Strategy": (1 + test_returns).cumprod(),
                                "Buy and hold": (1 + test_hold).cumprod()}),
    }


def write_report(out, ticker, close, result, cost):
    out.mkdir(parents=True, exist_ok=True)
    close.to_csv(out / "prices.csv", header=["close"])
    result["curves"].plot(figsize=(9, 4.5), title=f"{ticker}: out-of-sample growth of 1")
    plt.tight_layout()
    plt.savefig(out / "equity.png", dpi=130)
    plt.close()
    report = f"""# {ticker} moving-average crossover

Data: {len(close)} daily closes, {close.index[0]:%Y-%m-%d} to {close.index[-1]:%Y-%m-%d}.
Parameters chosen on data up to {result['split']:%Y-%m-%d}: fast {result['fast']}, slow {result['slow']}.
Cost: {cost * 1e4:.0f} basis points each time the position changes.

{table({"Training": result["train"], "Test (unseen)": result["test"], "Buy and hold (test)": result["hold"]})}

![equity curve](equity.png)
"""
    (out / "report.md").write_text(report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default="^NSEI", help="Yahoo Finance symbol (default: NIFTY 50)")
    ap.add_argument("--start", default="2012-01-01")
    ap.add_argument("--end", default=None, help="exclusive end date; default is today")
    ap.add_argument("--cost-bps", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    close = clean(download(a.ticker, a.start, a.end))
    cost = a.cost_bps / 1e4
    print(write_report(a.out, a.ticker, close, run(close, cost), cost))


if __name__ == "__main__":
    main()
