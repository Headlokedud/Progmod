"""Orchestrate running one strategy across many markets and summarise results."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import data as data_mod
from .engine import BacktestResult, run_engine
from .metrics import compute_metrics
from .strategy import LoadedStrategy, load_strategy


@dataclass
class MultiMarketResult:
    """Aggregate output of running a strategy over several markets."""

    strategy_name: str
    strategy_kind: str
    results: dict[str, BacktestResult] = field(default_factory=dict)
    metrics: dict[str, dict] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    combined_equity: pd.Series | None = None

    def overview(self) -> pd.DataFrame:
        """Per-market metrics as a DataFrame, with an AGGREGATE summary row.

        The aggregate row averages the per-market metrics and reports the
        equal-weight combined portfolio's own total return / Sharpe / drawdown.
        """

        if not self.metrics:
            return pd.DataFrame()

        table = pd.DataFrame(self.metrics).T
        table.index.name = "Market"

        agg = table.mean(numeric_only=True)
        if self.combined_equity is not None and len(self.combined_equity) > 1:
            from .metrics import max_drawdown

            combo_ret = self.combined_equity.pct_change().fillna(0.0)
            init = float(self.combined_equity.iloc[0])
            agg["Total Return"] = float(self.combined_equity.iloc[-1] / init - 1.0)
            std = float(combo_ret.std(ddof=0))
            agg["Sharpe"] = (
                float(combo_ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
            )
            agg["Max Drawdown"], _ = max_drawdown(self.combined_equity)
            agg["Final Equity"] = float(self.combined_equity.iloc[-1])

        table.loc["AGGREGATE"] = agg
        return table


def run_backtest(
    strategy_code: str | LoadedStrategy,
    markets: list[str] | None = None,
    *,
    initial_capital: float = 10_000.0,
    commission: float = 0.0005,
    market_frames: dict[str, pd.DataFrame] | None = None,
) -> MultiMarketResult:
    """Run a strategy across ``markets`` and return a :class:`MultiMarketResult`.

    ``strategy_code`` may be raw source or an already-loaded strategy.
    ``market_frames`` lets callers supply custom OHLCV frames (e.g. uploaded
    CSVs); otherwise bundled markets are loaded by name.
    """

    strategy = (
        strategy_code
        if isinstance(strategy_code, LoadedStrategy)
        else load_strategy(strategy_code)
    )

    if market_frames is None:
        names = markets if markets is not None else data_mod.list_markets()
        market_frames = {name: data_mod.load_market(name) for name in names}
    elif markets is not None:
        market_frames = {k: market_frames[k] for k in markets if k in market_frames}

    out = MultiMarketResult(
        strategy_name=strategy.name, strategy_kind=strategy.kind
    )

    equity_curves = []
    for name, df in market_frames.items():
        try:
            positions = strategy.positions(df)
            res = run_engine(
                df,
                positions,
                market=name,
                initial_capital=initial_capital,
                commission=commission,
            )
            out.results[name] = res
            out.metrics[name] = compute_metrics(res)
            # Normalise each equity curve to 1.0 for equal-weight combination.
            equity_curves.append(res.equity / res.initial_capital)
        except Exception as exc:  # noqa: BLE001 - isolate per-market failures
            out.errors[name] = str(exc)

    if equity_curves:
        combined = pd.concat(equity_curves, axis=1).ffill().fillna(1.0)
        out.combined_equity = combined.mean(axis=1) * initial_capital

    return out
