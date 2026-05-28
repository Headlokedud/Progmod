"""Streamlit dashboard for the trading strategy tester.

Run with::

    streamlit run tradetester/app.py

Paste or upload a strategy, pick markets, set capital/costs, and explore the
overview plus per-market drilldown charts.
"""

from __future__ import annotations

import os
import sys

# Allow `streamlit run tradetester/app.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tradetester import data as data_mod
from tradetester.metrics import PERCENT_METRICS, max_drawdown
from tradetester.runner import run_backtest
from tradetester.strategy import load_strategy

EXAMPLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"
)


def _load_example(name: str) -> str:
    path = os.path.join(EXAMPLES_DIR, name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    return "def generate_signals(df):\n    return (df['close'] > df['close'].rolling(50).mean()).astype(float)\n"


def _format_overview(table: pd.DataFrame) -> pd.DataFrame:
    fmt = table.copy()
    for col in fmt.columns:
        if col in PERCENT_METRICS:
            fmt[col] = fmt[col].map(lambda v: f"{v:.2%}")
        elif col in {"Sharpe", "Sortino", "Calmar", "Profit Factor", "Avg Win", "Avg Loss"}:
            fmt[col] = fmt[col].map(lambda v: f"{v:.2f}")
        elif col in {"Trades", "Max DD Duration"}:
            fmt[col] = fmt[col].map(lambda v: f"{int(v)}")
        elif col == "Final Equity":
            fmt[col] = fmt[col].map(lambda v: f"{v:,.0f}")
    return fmt


def _equity_figure(equity: pd.Series, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity.index, y=equity.values, name="Equity"))
    fig.update_layout(title=title, height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _drilldown_figure(res) -> go.Figure:
    df = res.df
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df.index, y=df["close"], name="Close", line=dict(color="#888"))
    )
    # Shade long/short exposure as markers on the price line.
    longs = res.positions[res.positions > 0]
    shorts = res.positions[res.positions < 0]
    if len(longs):
        fig.add_trace(
            go.Scatter(
                x=longs.index, y=df["close"].reindex(longs.index), mode="markers",
                name="Long", marker=dict(color="green", size=4),
            )
        )
    if len(shorts):
        fig.add_trace(
            go.Scatter(
                x=shorts.index, y=df["close"].reindex(shorts.index), mode="markers",
                name="Short", marker=dict(color="red", size=4),
            )
        )
    fig.update_layout(
        title="Price & exposure", height=320, margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig


def _drawdown_figure(equity: pd.Series) -> go.Figure:
    dd = equity / equity.cummax() - 1.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", line=dict(color="red"))
    )
    fig.update_layout(
        title="Drawdown", height=240, margin=dict(l=10, r=10, t=40, b=10),
        yaxis_tickformat=".0%",
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Trading Strategy Tester", layout="wide")
    st.title("📈 Trading Strategy Tester")
    st.caption(
        "Backtest a Python trading strategy across multiple markets and "
        "review the results."
    )

    with st.sidebar:
        st.header("Strategy")
        example = st.selectbox(
            "Load example",
            ["SMA crossover (signal fn)", "RSI mean-reversion (Strategy class)"],
        )
        example_file = (
            "sma_crossover.py"
            if example.startswith("SMA")
            else "rsi_meanreversion.py"
        )
        if st.button("↻ Reset editor to example"):
            st.session_state["code"] = _load_example(example_file)

        uploaded = st.file_uploader("…or upload a .py file", type=["py"])
        if uploaded is not None:
            st.session_state["code"] = uploaded.getvalue().decode("utf-8")

        st.header("Markets")
        markets = st.multiselect(
            "Select markets",
            data_mod.list_markets(),
            default=data_mod.list_markets(),
        )

        st.header("Parameters")
        initial_capital = st.number_input(
            "Initial capital", min_value=100.0, value=10_000.0, step=1000.0
        )
        commission_bps = st.number_input(
            "Commission (bps per turnover)", min_value=0.0, value=5.0, step=1.0
        )
        run = st.button("▶ Run backtest", type="primary", use_container_width=True)

    if "code" not in st.session_state:
        st.session_state["code"] = _load_example("sma_crossover.py")

    st.subheader("Strategy code")
    code = st.text_area(
        "Define generate_signals(df) or a Strategy subclass",
        value=st.session_state["code"],
        height=280,
        key="code",
    )

    if not run:
        st.info("Configure your strategy and markets in the sidebar, then run.")
        return

    if not markets:
        st.warning("Select at least one market.")
        return

    # Validate the strategy first for a clear error message.
    try:
        loaded = load_strategy(code)
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.spinner("Running backtest…"):
        result = run_backtest(
            loaded,
            markets,
            initial_capital=initial_capital,
            commission=commission_bps / 10_000.0,
        )

    st.success(
        f"Ran **{loaded.name}** ({loaded.kind} strategy) across "
        f"{len(result.results)} market(s)."
    )

    for name, err in result.errors.items():
        st.warning(f"{name}: {err}")

    table = result.overview()
    if table.empty:
        st.error("No results produced.")
        return

    # Headline KPIs from the aggregate row.
    agg = table.loc["AGGREGATE"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Portfolio return", f"{agg['Total Return']:.2%}")
    c2.metric("Avg Sharpe", f"{agg['Sharpe']:.2f}")
    c3.metric("Portfolio max DD", f"{agg['Max Drawdown']:.2%}")
    c4.metric("Avg win rate", f"{agg['Win Rate']:.2%}")

    st.subheader("Overview across markets")
    st.dataframe(_format_overview(table), use_container_width=True)

    if result.combined_equity is not None:
        st.subheader("Combined equity curve (equal-weight portfolio)")
        st.plotly_chart(
            _equity_figure(result.combined_equity, "Equal-weight portfolio"),
            use_container_width=True,
        )

    st.subheader("Per-market drilldown")
    available = list(result.results.keys())
    if available:
        sel = st.selectbox("Market", available)
        res = result.results[sel]
        left, right = st.columns(2)
        left.plotly_chart(_drilldown_figure(res), use_container_width=True)
        right.plotly_chart(
            _equity_figure(res.equity, f"{sel} equity"), use_container_width=True
        )
        st.plotly_chart(_drawdown_figure(res.equity), use_container_width=True)

        st.markdown("**Metrics**")
        single = _format_overview(table.loc[[sel]])
        st.dataframe(single, use_container_width=True)


if __name__ == "__main__":
    main()
