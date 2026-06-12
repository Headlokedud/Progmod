import os

import pytest

from tradetester import data as data_mod
from tradetester.runner import run_backtest
from tradetester.strategy import load_strategy

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples")


def _read(name):
    with open(os.path.join(EXAMPLES, name), encoding="utf-8") as fh:
        return fh.read()


def test_signal_strategy_across_all_markets():
    result = run_backtest(_read("sma_crossover.py"))
    markets = data_mod.list_markets()
    assert set(result.results) == set(markets)
    table = result.overview()
    # One row per market plus the AGGREGATE row.
    assert len(table) == len(markets) + 1
    assert "AGGREGATE" in table.index
    assert result.strategy_kind == "signals"


def test_event_strategy_runs():
    result = run_backtest(_read("rsi_meanreversion.py"), ["CHOPPY", "TRENDUP"])
    assert result.strategy_kind == "event"
    assert set(result.results) == {"CHOPPY", "TRENDUP"}
    assert result.combined_equity is not None


def test_bad_code_raises_clear_error():
    with pytest.raises(ValueError):
        load_strategy("this is not python !!!")


def test_no_strategy_defined_raises():
    with pytest.raises(ValueError):
        load_strategy("x = 1\n")


def test_signal_and_event_agree_on_constant_long():
    # A signal fn and an event class that are both always-long should yield
    # the same equity curve on the same market.
    sig = "def generate_signals(df):\n    return df['close'] * 0 + 1.0\n"
    evt = (
        "class S(Strategy):\n"
        "    def on_bar(self, ctx):\n"
        "        ctx.buy()\n"
    )
    r_sig = run_backtest(sig, ["TRENDUP"], commission=0.0)
    r_evt = run_backtest(evt, ["TRENDUP"], commission=0.0)
    e1 = r_sig.results["TRENDUP"].equity.iloc[-1]
    e2 = r_evt.results["TRENDUP"].equity.iloc[-1]
    assert e1 == pytest.approx(e2)
