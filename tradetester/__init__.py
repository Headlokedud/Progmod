"""tradetester: backtest Python trading strategies across multiple markets.

Quick start::

    from tradetester import run_backtest
    result = run_backtest(open("examples/sma_crossover.py").read())
    print(result.overview())

Author strategies in one of two ways:

* a vectorized ``generate_signals(df) -> pandas.Series`` of positions, or
* a subclass of :class:`Strategy` implementing ``on_bar(ctx)``.
"""

from .data import list_markets, load_csv, load_market
from .engine import BacktestResult, Trade, run_engine
from .metrics import compute_metrics
from .runner import MultiMarketResult, run_backtest
from .strategy import (
    LoadedStrategy,
    Strategy,
    StrategyContext,
    load_strategy,
    load_strategy_file,
)

__all__ = [
    "Strategy",
    "StrategyContext",
    "LoadedStrategy",
    "load_strategy",
    "load_strategy_file",
    "run_engine",
    "BacktestResult",
    "Trade",
    "compute_metrics",
    "run_backtest",
    "MultiMarketResult",
    "list_markets",
    "load_market",
    "load_csv",
]
