import numpy as np
import pandas as pd
import pytest

from tradetester.engine import run_engine
from tradetester.metrics import compute_metrics, max_drawdown


def _frame(closes):
    idx = pd.bdate_range("2020-01-01", periods=len(closes))
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes,
         "volume": np.ones(len(closes))},
        index=idx,
    )


def test_max_drawdown_simple():
    equity = pd.Series([100, 120, 60, 80, 200])
    mdd, dur = max_drawdown(equity)
    # Worst drop is 120 -> 60 = -50%.
    assert mdd == pytest.approx(-0.5)
    assert dur >= 1


def test_max_drawdown_monotonic_is_zero():
    equity = pd.Series([100, 110, 121, 133])
    mdd, dur = max_drawdown(equity)
    assert mdd == pytest.approx(0.0)
    assert dur == 0


def test_metrics_keys_and_total_return():
    closes = list(100 * np.cumprod(np.r_[1.0, np.full(20, 1.01)]))
    df = _frame(closes)
    positions = pd.Series(1.0, index=df.index)
    res = run_engine(df, positions, initial_capital=1000.0, commission=0.0)
    m = compute_metrics(res)
    for key in ("Total Return", "Sharpe", "Max Drawdown", "Win Rate", "CAGR"):
        assert key in m
    assert m["Total Return"] > 0
    assert m["Final Equity"] > 1000.0


def test_positive_series_positive_sharpe():
    closes = list(100 * np.cumprod(np.r_[1.0, np.full(30, 1.005)]))
    df = _frame(closes)
    res = run_engine(df, pd.Series(1.0, index=df.index), commission=0.0)
    m = compute_metrics(res)
    assert m["Sharpe"] > 0
