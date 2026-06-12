# Progmod — Trading Strategy Tester

A small, fully-offline backtesting tool: write a trading strategy in Python,
test it across several different markets, and get an overview of the results in
an interactive web dashboard.

- **No API keys, no network.** Markets are deterministic synthetic datasets
  (bundled as CSVs + regenerable from seeds), spanning different regimes:
  trending up, trending down, choppy/mean-reverting, high-volatility, and a
  low-volatility blue chip.
- **Two ways to write a strategy** — a simple vectorized signal function, or an
  event-driven class.
- **Overview + drilldown** — per-market metrics (return, Sharpe, max drawdown,
  win rate, …), an equal-weight combined equity curve, and per-market charts.

## Quick start

```bash
pip install -r requirements.txt

# Option A — interactive web dashboard
streamlit run tradetester/app.py
#   (or: ./run.sh  — installs deps, builds data, launches the dashboard)

# Option B — headless: print the overview table for a strategy file
python run_cli.py examples/sma_crossover.py
python run_cli.py examples/rsi_meanreversion.py --capital 50000 --commission 10
```

## Writing a strategy

A strategy outputs a **target position** per bar, in `[-1, 1]`
(`+1` fully long, `-1` fully short, `0` flat).

### Style 1 — vectorized signal function

Define `generate_signals(df)` returning a `pandas.Series` aligned to `df`.
`df` is an OHLCV frame (`open, high, low, close, volume`) indexed by date.

```python
def generate_signals(df):
    fast = df["close"].rolling(20).mean()
    slow = df["close"].rolling(50).mean()
    return (fast > slow).astype(float)   # long in uptrends, flat otherwise
```

### Style 2 — event-driven class

Subclass `Strategy` (injected into your code's namespace) and implement
`on_bar(ctx)`. Optionally precompute indicators in `init()` from `self.data`.
`ctx` exposes the current bar without lookahead and lets you set exposure:

```python
class MyStrategy(Strategy):
    def init(self):
        self.ma = self.data["close"].rolling(50).mean()

    def on_bar(self, ctx):
        if ctx.price > self.ma.iloc[ctx.i]:
            ctx.buy()      # ctx.sell(), ctx.flat(), ctx.set_position(w) also work
        else:
            ctx.flat()
```

See [`examples/`](examples/) for both styles fully worked out.

## How it works

| Module | Responsibility |
| --- | --- |
| `tradetester/data.py` | Market registry, synthetic generator, CSV loaders |
| `tradetester/strategy.py` | `Strategy`/`StrategyContext`, code loader (both styles) |
| `tradetester/engine.py` | Backtest engine: positions → equity, returns, trades |
| `tradetester/metrics.py` | Performance metrics from a backtest result |
| `tradetester/runner.py` | Run one strategy across many markets → overview |
| `tradetester/app.py` | Streamlit dashboard |

**No lookahead bias:** a position decided on bar *t* is applied to the
*t → t+1* return (positions are shifted one bar). Transaction costs are charged
on turnover whenever the position changes.

## Programmatic use

```python
from tradetester import run_backtest

result = run_backtest(open("examples/sma_crossover.py").read())
print(result.overview())          # DataFrame: one row per market + AGGREGATE
print(result.combined_equity)     # equal-weight portfolio equity curve
```

## Tests

```bash
pytest -q
```
