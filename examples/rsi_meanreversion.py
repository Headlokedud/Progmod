"""RSI mean-reversion (event-driven Strategy-class style).

Buy when RSI is oversold, exit when it returns to neutral. Demonstrates the
event-driven interface: subclass ``Strategy``, precompute indicators in
``init()`` from ``self.data``, and act each bar in ``on_bar(ctx)``.
"""

PERIOD = 14
OVERSOLD = 30
EXIT = 50


def _rsi(close, period):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, float("nan"))
    return 100 - 100 / (1 + rs)


class RsiMeanReversion(Strategy):
    def init(self):
        self.rsi = _rsi(self.data["close"], PERIOD)

    def on_bar(self, ctx):
        rsi = self.rsi.iloc[ctx.i]
        if rsi != rsi:  # NaN during warm-up
            return
        if ctx.position == 0 and rsi < OVERSOLD:
            ctx.buy()
        elif ctx.position > 0 and rsi > EXIT:
            ctx.flat()
