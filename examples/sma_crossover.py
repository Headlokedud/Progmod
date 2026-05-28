"""Simple moving-average crossover (vectorized signal style).

Go long when the fast SMA is above the slow SMA, flat otherwise. This is the
simplest authoring style: define ``generate_signals(df)`` returning a Series of
target positions (here 1 = long, 0 = flat) aligned to ``df``.
"""

FAST = 20
SLOW = 50


def generate_signals(df):
    fast = df["close"].rolling(FAST).mean()
    slow = df["close"].rolling(SLOW).mean()
    # 1 when fast above slow (uptrend), 0 otherwise.
    return (fast > slow).astype(float)
