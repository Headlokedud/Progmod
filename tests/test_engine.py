import numpy as np
import pandas as pd

from tradetester.engine import run_engine


def _frame(closes):
    idx = pd.bdate_range("2020-01-01", periods=len(closes))
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": np.ones(len(closes)),
        },
        index=idx,
    )


def test_constant_long_matches_buy_and_hold():
    closes = [100.0, 110.0, 121.0, 133.1]  # +10% each step
    df = _frame(closes)
    positions = pd.Series(1.0, index=df.index)
    res = run_engine(df, positions, initial_capital=1000.0, commission=0.0)
    # Position decided on bar 0 is applied from bar 1 onward -> full buy & hold
    # over the three subsequent returns: 1.1**3.
    expected = 1000.0 * 1.1**3
    assert res.equity.iloc[-1] == pytest_approx(expected)


def test_flat_strategy_no_pnl():
    df = _frame([100.0, 105.0, 102.0, 108.0])
    positions = pd.Series(0.0, index=df.index)
    res = run_engine(df, positions, initial_capital=1000.0, commission=0.001)
    assert res.equity.iloc[-1] == pytest_approx(1000.0)
    assert res.trades == []


def test_commission_reduces_return():
    df = _frame([100.0, 110.0, 121.0])
    positions = pd.Series(1.0, index=df.index)
    no_cost = run_engine(df, positions, commission=0.0).equity.iloc[-1]
    with_cost = run_engine(df, positions, commission=0.01).equity.iloc[-1]
    assert with_cost < no_cost


def test_no_lookahead_first_bar_return_ignored():
    # A big jump on the first return should not be captured because the
    # position from bar 0 is applied to the bar 0 -> 1 return only after shift.
    df = _frame([100.0, 200.0, 200.0])
    # Enter only on the last bar; should capture none of the early jump.
    positions = pd.Series([0.0, 0.0, 1.0], index=df.index)
    res = run_engine(df, positions, initial_capital=1000.0, commission=0.0)
    assert res.equity.iloc[-1] == pytest_approx(1000.0)


def test_trades_extracted():
    df = _frame([100.0, 110.0, 110.0, 110.0, 121.0])
    positions = pd.Series([1.0, 1.0, 0.0, 1.0, 1.0], index=df.index)
    res = run_engine(df, positions, commission=0.0)
    assert len(res.trades) == 2


# Minimal local approx helper to avoid importing pytest at module import time
# in non-test contexts.
def pytest_approx(value, rel=1e-9):
    import pytest

    return pytest.approx(value, rel=rel)
