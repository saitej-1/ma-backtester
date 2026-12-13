"""Run: python test_backtest.py"""
import numpy as np
import pandas as pd

from backtest import backtest, clean, metrics, run, trade_returns

days = pd.date_range("2020-01-01", periods=8)


def test_no_lookahead():
    a = pd.Series([10, 11, 12, 13, 14, 15, 16, 17.0], index=days)
    b = a.copy()
    b.iloc[-1] = 1.0  # changing the last price must not change any position
    assert backtest(a, 2, 3, 0)[1].equals(backtest(b, 2, 3, 0)[1])
    position = backtest(a, 2, 3, 0)[1]
    assert position.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]  # signal on day 3, held from day 4


def test_costs_and_trades():
    returns = pd.Series([0, 0.1, -0.01, 0, 0.05, 0, 0, 0], index=days)
    position = pd.Series([0, 1, 0, 0, 1, 1, 0, 0.0], index=days)
    trades = trade_returns(returns, position)
    assert np.allclose(trades.values, [1.1 * 0.99 - 1, 0.05])
    a = pd.Series([10, 11, 12, 13, 14, 15, 16, 17.0], index=days)
    assert np.isclose(backtest(a, 2, 3, 0.001)[0].sum() + 0.001, backtest(a, 2, 3, 0)[0].sum())


def test_metrics():
    m = metrics(pd.Series([-0.5, 1.0], index=days[:2]))
    assert np.isclose(m["Total return"], 0.0) and np.isclose(m["Max drawdown"], -0.5)


def test_clean():
    s = pd.Series([2.0, np.nan, -1.0, 3.0], index=[days[1], days[2], days[3], days[0]])
    assert clean(s).tolist() == [3.0, 2.0]


def test_parameters_ignore_test_period():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 1000)),
                      index=pd.date_range("2018-01-01", periods=1000))
    changed = close.copy()
    changed.iloc[700:] = changed.iloc[700:][::-1].values
    a, b = run(close, 0.001), run(changed, 0.001)
    assert (a["fast"], a["slow"]) == (b["fast"], b["slow"])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
