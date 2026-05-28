"""Strategy interfaces and the loader that turns user code into positions.

Two authoring styles are supported and both reduce to the same output: a
target-position :class:`pandas.Series` aligned to the market's index, where each
value is the desired exposure for that bar in ``[-1, 1]`` (``+1`` fully long,
``-1`` fully short, ``0`` flat).

1. **Vectorized** -- define ``generate_signals(df) -> Series``.
2. **Event-driven** -- subclass :class:`Strategy` and implement ``on_bar(ctx)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


class StrategyContext:
    """Per-bar view handed to :meth:`Strategy.on_bar`.

    Exposes only information available up to and including the current bar, so
    strategies cannot peek into the future. The strategy expresses intent by
    setting a target position via :meth:`set_position` / :meth:`buy` etc.
    """

    def __init__(self, df: pd.DataFrame):
        self._df = df
        self._i = 0
        self._position = 0.0
        self.positions = np.zeros(len(df))

    # -- read access -------------------------------------------------------
    @property
    def i(self) -> int:
        """Index of the current bar (0-based)."""
        return self._i

    @property
    def bar(self) -> pd.Series:
        """The current OHLCV bar."""
        return self._df.iloc[self._i]

    @property
    def price(self) -> float:
        """Current close price."""
        return float(self._df["close"].iloc[self._i])

    @property
    def history(self) -> pd.DataFrame:
        """All bars up to and including the current one (no lookahead)."""
        return self._df.iloc[: self._i + 1]

    @property
    def position(self) -> float:
        """Current target position weight in ``[-1, 1]``."""
        return self._position

    # -- intent ------------------------------------------------------------
    def set_position(self, weight: float) -> None:
        """Set the target exposure for this bar (clamped to ``[-1, 1]``)."""
        self._position = float(np.clip(weight, -1.0, 1.0))

    def buy(self, weight: float = 1.0) -> None:
        """Go long ``weight`` (default fully long)."""
        self.set_position(abs(weight))

    def sell(self, weight: float = 1.0) -> None:
        """Go short ``weight`` (default fully short)."""
        self.set_position(-abs(weight))

    def flat(self) -> None:
        """Close any position."""
        self.set_position(0.0)


class Strategy:
    """Base class for event-driven strategies.

    Subclasses implement :meth:`on_bar`. Optional :meth:`init` runs once before
    the first bar -- a good place to precompute indicators from ``self.data``.
    """

    def init(self) -> None:  # pragma: no cover - optional hook
        """Optional one-time setup. ``self.data`` holds the full frame."""

    def on_bar(self, ctx: StrategyContext) -> None:  # pragma: no cover - abstract
        raise NotImplementedError("Strategy subclasses must implement on_bar")

    # Internal: bound by the loader before a run.
    data: pd.DataFrame


PositionFn = Callable[[pd.DataFrame], pd.Series]


def _normalize_positions(raw, index: pd.Index) -> pd.Series:
    """Coerce arbitrary signal output into a clean position Series."""

    series = pd.Series(raw, index=index) if not isinstance(raw, pd.Series) else raw
    series = series.reindex(index).astype(float)
    series = series.ffill().fillna(0.0)
    return series.clip(-1.0, 1.0)


def _run_event_strategy(strategy: Strategy, df: pd.DataFrame) -> pd.Series:
    """Drive an event-driven strategy bar by bar into a position Series."""

    strategy.data = df
    strategy.init()
    ctx = StrategyContext(df)
    for i in range(len(df)):
        ctx._i = i
        strategy.on_bar(ctx)
        ctx.positions[i] = ctx._position
    return pd.Series(ctx.positions, index=df.index)


class LoadedStrategy:
    """A user strategy normalised to ``positions(df) -> Series``."""

    def __init__(self, name: str, kind: str, fn: PositionFn):
        self.name = name
        self.kind = kind  # "signals" or "event"
        self._fn = fn

    def positions(self, df: pd.DataFrame) -> pd.Series:
        return _normalize_positions(self._fn(df), df.index)


def load_strategy(code: str, *, name: str = "strategy") -> LoadedStrategy:
    """Compile user ``code`` and return a :class:`LoadedStrategy`.

    The code runs in a namespace pre-populated with :class:`Strategy`,
    :class:`StrategyContext`, ``pd`` and ``np``. After execution the loader
    looks for either a ``generate_signals`` callable or a single
    :class:`Strategy` subclass. Errors raise ``ValueError`` with a clear
    message suitable for surfacing in the dashboard.
    """

    namespace: dict = {
        "Strategy": Strategy,
        "StrategyContext": StrategyContext,
        "pd": pd,
        "np": np,
    }
    try:
        compiled = compile(code, filename=f"<{name}>", mode="exec")
        exec(compiled, namespace)  # noqa: S102 - intentional user code execution
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in strategy code: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Error while loading strategy code: {exc}") from exc

    gen = namespace.get("generate_signals")
    subclasses = [
        obj
        for obj in namespace.values()
        if isinstance(obj, type)
        and issubclass(obj, Strategy)
        and obj is not Strategy
    ]

    if callable(gen):
        return LoadedStrategy(name, "signals", gen)

    if len(subclasses) == 1:
        cls = subclasses[0]
        return LoadedStrategy(name, "event", lambda df: _run_event_strategy(cls(), df))

    if len(subclasses) > 1:
        raise ValueError(
            "Multiple Strategy subclasses found; define exactly one, "
            "or provide a generate_signals(df) function instead."
        )

    raise ValueError(
        "No strategy found. Define either a generate_signals(df) function "
        "or a single subclass of Strategy implementing on_bar(ctx)."
    )


def load_strategy_file(path: str) -> LoadedStrategy:
    """Load a strategy from a ``.py`` file path."""

    with open(path, "r", encoding="utf-8") as fh:
        code = fh.read()
    import os

    return load_strategy(code, name=os.path.splitext(os.path.basename(path))[0])
