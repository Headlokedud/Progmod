"""Performance metrics computed from a :class:`~tradetester.engine.BacktestResult`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

TRADING_DAYS = 252


def _infer_periods_per_year(index: pd.Index) -> float:
    """Estimate the annualization factor from the index spacing."""

    if len(index) < 3 or not isinstance(index, pd.DatetimeIndex):
        return TRADING_DAYS
    deltas = np.diff(index.values).astype("timedelta64[s]").astype(float)
    median_seconds = float(np.median(deltas))
    if median_seconds <= 0:
        return TRADING_DAYS
    days = median_seconds / 86400.0
    if days >= 0.9:  # daily-ish data -> trading days per year
        return TRADING_DAYS
    return 31_557_600.0 / median_seconds  # sub-daily: seconds in a year


def max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Return ``(max_drawdown, duration_in_bars)``. Drawdown is negative."""

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    mdd = float(drawdown.min()) if len(drawdown) else 0.0

    # Longest stretch spent below a prior peak.
    underwater = (equity < running_max).values
    longest = current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return mdd, longest


def compute_metrics(result: BacktestResult) -> dict:
    """Compute a dict of headline performance statistics for one backtest."""

    equity = result.equity
    returns = result.returns
    ppy = _infer_periods_per_year(equity.index)

    total_return = (
        float(equity.iloc[-1] / result.initial_capital - 1.0) if len(equity) else 0.0
    )
    n = len(returns)
    years = n / ppy if ppy else 0.0
    cagr = (
        float((equity.iloc[-1] / result.initial_capital) ** (1.0 / years) - 1.0)
        if years > 0 and equity.iloc[-1] > 0
        else 0.0
    )

    std = float(returns.std(ddof=0))
    ann_vol = std * np.sqrt(ppy)
    mean = float(returns.mean())
    sharpe = (mean / std * np.sqrt(ppy)) if std > 0 else 0.0

    downside = returns[returns < 0]
    dstd = float(downside.std(ddof=0)) if len(downside) else 0.0
    sortino = (mean / dstd * np.sqrt(ppy)) if dstd > 0 else 0.0

    mdd, mdd_dur = max_drawdown(equity)
    calmar = (cagr / abs(mdd)) if mdd < 0 else 0.0

    exposure = float((result.positions != 0).mean()) if len(result.positions) else 0.0

    trades = result.trades
    wins = [t for t in trades if t.return_pct > 0]
    losses = [t for t in trades if t.return_pct < 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    avg_win = float(np.mean([t.return_pct for t in wins])) if wins else 0.0
    avg_loss = float(np.mean([t.return_pct for t in losses])) if losses else 0.0
    gross_win = sum(t.return_pct for t in wins)
    gross_loss = -sum(t.return_pct for t in losses)
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf") if gross_win > 0 else 0.0

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Ann. Volatility": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": mdd,
        "Max DD Duration": mdd_dur,
        "Calmar": calmar,
        "Exposure": exposure,
        "Trades": len(trades),
        "Win Rate": win_rate,
        "Avg Win": avg_win,
        "Avg Loss": avg_loss,
        "Profit Factor": profit_factor,
        "Final Equity": float(equity.iloc[-1]) if len(equity) else result.initial_capital,
    }


# Metrics formatted as percentages when displayed.
PERCENT_METRICS = {
    "Total Return",
    "CAGR",
    "Ann. Volatility",
    "Max Drawdown",
    "Exposure",
    "Win Rate",
    "Avg Win",
    "Avg Loss",
}
