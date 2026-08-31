"""
fibonacci_strategy.py

Backtests a rule-based Fibonacci retracement strategy:

  1. Identify swing highs/lows using a fixed trailing/leading window
     (reproducible, not hand-picked after the fact).
  2. Only trade in an established uptrend: 50-day EMA > 200-day EMA.
  3. After a swing high, wait for price to pull back to the 61.8%
     retracement level (measured from the prior swing low to that high)
     and close back above it -> enter long.
  4. Stop-loss: the prior swing low.
  5. Target: the prior swing high (0% retracement level), i.e. a
     round-trip back to the recent high.
  6. Record every trade's outcome as an R-multiple:
         R = (exit_price - entry_price) / (entry_price - stop_price)

This produces a trade log of REAL, rule-based outcomes -- not assumed
win rates -- which is what feeds the Monte Carlo engine in monte_carlo.py.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


SWING_WINDOW = 10       # bars on each side to confirm a swing high/low
EMA_FAST = 50
EMA_SLOW = 200
FIB_ENTRY_LEVEL = 0.618  # retracement level that triggers entry
MAX_HOLD_DAYS = 60       # time-based exit if neither stop nor target hit
COST_PER_TRADE_R = 0.02  # transaction cost as a fraction of 1R (set 0.0 to disable)


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    stop_price: float
    target_price: float
    exit_price: float
    exit_reason: str
    r_multiple: float


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EMA50"] = df["Close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=EMA_SLOW, adjust=False).mean()
    df["Uptrend"] = df["EMA50"] > df["EMA200"]
    return df


def find_swing_points(df: pd.DataFrame, window: int = SWING_WINDOW):
    """
    A bar is a swing high if its High is the max over [-window, +window].
    A bar is a swing low if its Low is the min over [-window, +window].
    Returns two boolean Series aligned to df.index.
    """
    highs = df["High"]
    lows = df["Low"]
    n = len(df)

    is_swing_high = np.zeros(n, dtype=bool)
    is_swing_low = np.zeros(n, dtype=bool)

    high_vals = highs.values
    low_vals = lows.values

    for i in range(window, n - window):
        window_high = high_vals[i - window: i + window + 1]
        window_low = low_vals[i - window: i + window + 1]
        if high_vals[i] == window_high.max():
            is_swing_high[i] = True
        if low_vals[i] == window_low.min():
            is_swing_low[i] = True

    return pd.Series(is_swing_high, index=df.index), pd.Series(is_swing_low, index=df.index)


def backtest_fibonacci_strategy(df: pd.DataFrame) -> list:
    """
    Runs the strategy described in the module docstring.
    Returns a list of Trade objects.
    """
    df = add_indicators(df)
    swing_high, swing_low = find_swing_points(df)
    df["SwingHigh"] = swing_high
    df["SwingLow"] = swing_low

    dates = df.index
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    uptrend = df["Uptrend"].values
    is_sh = df["SwingHigh"].values
    is_sl = df["SwingLow"].values

    trades = []
    in_position = False
    last_swing_low_price = None
    last_swing_low_idx = None
    last_swing_high_price = None
    last_swing_high_idx = None

    entry_price = stop_price = target_price = None
    entry_idx = None

    n = len(df)
    for i in range(n):
        # Track most recent confirmed swing low / swing high seen so far
        if is_sl[i]:
            last_swing_low_price = low[i]
            last_swing_low_idx = i
        if is_sh[i]:
            last_swing_high_price = high[i]
            last_swing_high_idx = i

        if in_position:
            # Check stop / target / time exit
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            held_days = i - entry_idx

            if hit_stop or hit_target or held_days >= MAX_HOLD_DAYS:
                if hit_stop and hit_target:
                    # Conservative assumption: stop hit first within the bar
                    exit_price, reason = stop_price, "stop"
                elif hit_stop:
                    exit_price, reason = stop_price, "stop"
                elif hit_target:
                    exit_price, reason = target_price, "target"
                else:
                    exit_price, reason = close[i], "time"

                risk_per_share = entry_price - stop_price
                r_multiple = (exit_price - entry_price) / risk_per_share if risk_per_share > 0 else 0.0
                r_multiple -= COST_PER_TRADE_R   # transaction costs

                trades.append(Trade(
                    entry_date=dates[entry_idx], exit_date=dates[i],
                    entry_price=entry_price, stop_price=stop_price,
                    target_price=target_price, exit_price=exit_price,
                    exit_reason=reason, r_multiple=r_multiple,
                ))
                in_position = False
            continue

        # Look for a new entry: need an established uptrend and both a
        # recent swing low and a more recent swing high to define the
        # retracement range.
        if (not uptrend[i]) or last_swing_low_price is None or last_swing_high_price is None:
            continue
        if last_swing_low_idx >= last_swing_high_idx:
            continue  # need low BEFORE high (i.e. we're in a pullback after a rally)

        swing_range = last_swing_high_price - last_swing_low_price
        if swing_range <= 0:
            continue

        fib_level_price = last_swing_high_price - FIB_ENTRY_LEVEL * swing_range

        # Entry trigger: today's low touched the fib level, and close
        # is back above it (rejection of the pullback).
        touched_level = low[i] <= fib_level_price
        closed_above = close[i] > fib_level_price

        if touched_level and closed_above:
            entry_price = close[i]
            stop_price = last_swing_low_price
            target_price = last_swing_high_price
            if entry_price <= stop_price:
                continue  # degenerate case, skip
            entry_idx = i
            in_position = True

    return trades


def trades_to_dataframe(trades: list) -> pd.DataFrame:
    return pd.DataFrame([{
        "entry_date": t.entry_date, "exit_date": t.exit_date,
        "entry_price": round(t.entry_price, 2), "stop_price": round(t.stop_price, 2),
        "target_price": round(t.target_price, 2), "exit_price": round(t.exit_price, 2),
        "exit_reason": t.exit_reason, "r_multiple": round(t.r_multiple, 3),
    } for t in trades])


def summarize_trades(trade_df: pd.DataFrame) -> dict:
    if trade_df.empty:
        return {"n_trades": 0}
    wins = trade_df[trade_df["r_multiple"] > 0]
    losses = trade_df[trade_df["r_multiple"] <= 0]
    return {
        "n_trades": len(trade_df),
        "win_rate": len(wins) / len(trade_df),
        "avg_win_r": wins["r_multiple"].mean() if len(wins) else 0.0,
        "avg_loss_r": abs(losses["r_multiple"].mean()) if len(losses) else 0.0,
        "expectancy_r": trade_df["r_multiple"].mean(),
        "best_trade_r": trade_df["r_multiple"].max(),
        "worst_trade_r": trade_df["r_multiple"].min(),
    }


if __name__ == "__main__":
    from data import load_price_data
    df = load_price_data("AAPL", "2015-01-01", "2024-01-01")
    trades = backtest_fibonacci_strategy(df)
    trade_df = trades_to_dataframe(trades)
    print(trade_df.head(10))
    print("\nSummary:", summarize_trades(trade_df))
