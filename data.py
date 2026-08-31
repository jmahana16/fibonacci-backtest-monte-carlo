"""
data.py
Loads daily OHLC price data for a ticker.

Tries yfinance first (real market data). If that fails -- e.g. no internet
access, rate-limited, bad ticker -- falls back to a synthetic Geometric
Brownian Motion price series so the rest of the pipeline can still be run
and tested end-to-end. When you run this on your own machine with internet
access, it will automatically use real data.
"""

import numpy as np
import pandas as pd


def load_price_data(ticker: str, start: str, end: str, seed: int = 42) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: Open, High, Low, Close, Volume
    indexed by date.
    """
    try:
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if df is None or df.empty:
            raise ValueError("Empty dataframe returned from yfinance")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        print(f"[data] Loaded {len(df)} real trading days for {ticker} from yfinance.")
        return df
    except Exception as e:
        print(f"[data] Could not fetch real data for {ticker} ({e}).")
        print("[data] Falling back to synthetic price data for pipeline testing.")
        # vary the seed by ticker so a basket doesn't produce identical series
        ticker_seed = seed + (abs(hash(ticker)) % 10_000)
        return _synthetic_ohlc(start, end, seed=ticker_seed)


def _synthetic_ohlc(start: str, end: str, seed: int = 42,
                     start_price: float = 150.0, annual_vol: float = 0.28,
                     annual_drift: float = 0.08) -> pd.DataFrame:
    """
    Generates a synthetic daily OHLC series via Geometric Brownian Motion,
    with intraday High/Low widened around Open/Close so swing-point and
    Fibonacci logic has realistic-looking data to work with.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)

    dt = 1 / 252
    mu, sigma = annual_drift, annual_vol
    shocks = rng.normal((mu - 0.5 * sigma ** 2) * dt, sigma * np.sqrt(dt), n)
    log_prices = np.log(start_price) + np.cumsum(shocks)
    close = np.exp(log_prices)

    open_ = np.empty(n)
    open_[0] = start_price
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.002, n - 1))

    intraday_range = np.abs(rng.normal(0, sigma * np.sqrt(dt) * 0.6, n)) * close
    high = np.maximum(open_, close) + intraday_range
    low = np.minimum(open_, close) - intraday_range
    volume = rng.integers(2_000_000, 8_000_000, n)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    print(f"[data] Generated {len(df)} synthetic trading days.")
    return df


if __name__ == "__main__":
    df = load_price_data("AAPL", "2018-01-01", "2024-01-01")
    print(df.head())
    print(df.tail())
