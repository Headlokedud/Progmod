"""Headless runner: backtest a strategy file across all bundled markets.

Usage::

    python run_cli.py examples/sma_crossover.py
    python run_cli.py examples/rsi_meanreversion.py --capital 50000 --commission 10

Prints the per-market overview table (no Streamlit / no network needed).
"""

from __future__ import annotations

import argparse

import pandas as pd

from tradetester.metrics import PERCENT_METRICS
from tradetester.runner import run_backtest
from tradetester.strategy import load_strategy_file


def _format(table: pd.DataFrame) -> pd.DataFrame:
    fmt = table.copy()
    for col in fmt.columns:
        if col in PERCENT_METRICS:
            fmt[col] = fmt[col].map(lambda v: f"{v:.2%}")
        elif col in {"Trades", "Max DD Duration"}:
            fmt[col] = fmt[col].map(lambda v: f"{int(v)}")
        else:
            fmt[col] = fmt[col].map(lambda v: f"{v:.2f}")
    return fmt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", help="Path to a strategy .py file")
    parser.add_argument("--markets", nargs="*", default=None, help="Subset of markets")
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument(
        "--commission", type=float, default=5.0, help="bps per turnover"
    )
    args = parser.parse_args()

    strategy = load_strategy_file(args.strategy)
    result = run_backtest(
        strategy,
        args.markets,
        initial_capital=args.capital,
        commission=args.commission / 10_000.0,
    )

    print(f"\nStrategy: {strategy.name} ({strategy.kind})")
    for name, err in result.errors.items():
        print(f"  ! {name}: {err}")

    table = _format(result.overview())
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print("\n" + table.to_string())


if __name__ == "__main__":
    main()
