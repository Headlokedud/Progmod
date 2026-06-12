"""Backtest engine: turn a target-position series into equity, returns, trades.

The engine is intentionally simple and vectorized. The strategy decides a
target position on bar ``t`` using information up to ``t``; that exposure is
applied to the return from ``t`` to ``t+1`` (i.e. positions are shifted one bar
forward) so there is no lookahead bias. Transaction costs are charged on the
turnover whenever the position changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Trade:
    """A round-trip position (entry -> exit) at a single direction."""

    direction: int  # +1 long, -1 short
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    return_pct: float  # strategy return contributed over the trade, net of costs


@dataclass
class BacktestResult:
    """Everything produced by a single-market backtest."""

    market: str
    df: pd.DataFrame
    positions: pd.Series  # target position per bar (pre-shift)
    returns: pd.Series  # per-bar strategy returns (net of costs)
    equity: pd.Series  # equity curve starting at initial_capital
    trades: list[Trade]
    initial_capital: float


def _extract_trades(
    df: pd.DataFrame, applied_pos: pd.Series, strat_returns: pd.Series
) -> list[Trade]:
    """Group consecutive non-zero exposure into round-trip trades."""

    trades: list[Trade] = []
    pos = applied_pos.values
    closes = df["close"].values
    index = df.index

    i = 0
    n = len(pos)
    while i < n:
        direction = np.sign(pos[i])
        if direction == 0:
            i += 1
            continue
        start = i
        # Extend while the sign of exposure is unchanged.
        while i + 1 < n and np.sign(pos[i + 1]) == direction:
            i += 1
        end = i
        seg_returns = strat_returns.iloc[start : end + 1]
        ret = float((1.0 + seg_returns).prod() - 1.0)
        trades.append(
            Trade(
                direction=int(direction),
                entry_date=index[start],
                exit_date=index[end],
                entry_price=float(closes[start]),
                exit_price=float(closes[end]),
                return_pct=ret,
            )
        )
        i += 1
    return trades


def run_engine(
    df: pd.DataFrame,
    positions: pd.Series,
    *,
    market: str = "market",
    initial_capital: float = 10_000.0,
    commission: float = 0.0005,
) -> BacktestResult:
    """Run a backtest for one market.

    Parameters
    ----------
    df:
        OHLCV frame indexed by date.
    positions:
        Target exposure per bar in ``[-1, 1]`` (decided using data up to that
        bar).
    commission:
        Proportional cost per unit of turnover (e.g. ``0.0005`` = 5 bps charged
        on a full 0 -> 1 position change).
    """

    positions = positions.reindex(df.index).ffill().fillna(0.0).clip(-1.0, 1.0)

    bar_returns = df["close"].pct_change().fillna(0.0)

    # Exposure decided at t is applied to the t -> t+1 return.
    applied_pos = positions.shift(1).fillna(0.0)
    gross = applied_pos * bar_returns

    # Turnover cost charged when the (pre-shift) target position changes.
    turnover = positions.diff().abs().fillna(positions.abs())
    cost = turnover * commission

    strat_returns = gross - cost
    equity = initial_capital * (1.0 + strat_returns).cumprod()

    trades = _extract_trades(df, applied_pos, strat_returns)

    return BacktestResult(
        market=market,
        df=df,
        positions=positions,
        returns=strat_returns,
        equity=equity,
        trades=trades,
        initial_capital=initial_capital,
    )
