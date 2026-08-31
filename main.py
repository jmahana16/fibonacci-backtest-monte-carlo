"""
main.py  --  MULTI-TICKER VERSION

Runs the full pipeline across a BASKET of tickers and pools the trade logs
before the Monte Carlo stage. Pooling matters: a single ticker produced only
~16 trades over 12 years, which is far too small a sample to draw conclusions
from. Ten tickers gets you into the low hundreds.

  1. Load price data for each ticker (yfinance)
  2. Backtest the Fibonacci retracement strategy on each -> trade logs
  3. Pool all trades, compute empirical win rate + R-multiples
  4. Bootstrap Monte Carlo from those pooled outcomes
  5. Save CSVs + charts to ./output/

CHANGE `TICKERS`, `START`, `END` BELOW TO WHATEVER YOU WANT TO TEST.
US symbols: AAPL, MSFT, NVDA. NSE India: RELIANCE.NS, INFY.NS. NYSE ADR: INFY
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_price_data
from fibonacci_strategy import backtest_fibonacci_strategy, trades_to_dataframe, summarize_trades
from monte_carlo import kelly_fraction, simulate_paths, sweep_risk_levels

OUTPUT_DIR = "output"

# ----------------------- EDIT THESE -----------------------
TICKERS = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "AVGO", "COST", "PEP", "ADBE",
]
START = "2012-01-01"
END = "2024-01-01"
CURRENT_RISK = 0.01      # your actual risk per trade
# ----------------------------------------------------------

N_PATHS = 10_000
N_TRADES_PER_PATH = 200
RUIN_THRESHOLD = 0.5     # "ruin" = equity below 50% of starting capital
RISK_LEVELS = np.arange(0.0025, 0.0525, 0.0025)


def run_all_tickers():
    """Backtest every ticker, return a single pooled trade DataFrame."""
    all_trades = []
    per_ticker_rows = []

    for ticker in TICKERS:
        print(f"\n--- {ticker} ---")
        try:
            df = load_price_data(ticker, START, END)
        except Exception as e:
            print(f"  skipped ({e})")
            continue

        trades = backtest_fibonacci_strategy(df)
        tdf = trades_to_dataframe(trades)
        if tdf.empty:
            print("  no trades generated")
            continue

        tdf["ticker"] = ticker
        all_trades.append(tdf)

        s = summarize_trades(tdf)
        per_ticker_rows.append({
            "ticker": ticker,
            "n_trades": s["n_trades"],
            "win_rate": round(s["win_rate"], 3),
            "expectancy_r": round(s["expectancy_r"], 3),
        })
        print(f"  {s['n_trades']} trades | win rate {s['win_rate']:.1%} | expectancy {s['expectancy_r']:+.3f}R")

    if not all_trades:
        return pd.DataFrame(), pd.DataFrame()

    pooled = pd.concat(all_trades, ignore_index=True)
    return pooled, pd.DataFrame(per_ticker_rows)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    from fibonacci_strategy import COST_PER_TRADE_R
    print("STAGE 1: Fibonacci Strategy Backtest across", len(TICKERS), "tickers")
    print(f"         (transaction cost: {COST_PER_TRADE_R}R per trade)")
    print("=" * 70)

    pooled, per_ticker = run_all_tickers()
    if pooled.empty:
        print("\nNo trades generated across any ticker. Widen the date range or loosen the rules.")
        return

    pooled.to_csv(f"{OUTPUT_DIR}/pooled_trade_log.csv", index=False)
    per_ticker.to_csv(f"{OUTPUT_DIR}/per_ticker_summary.csv", index=False)

    stats = summarize_trades(pooled)
    print("\n" + "=" * 70)
    print("POOLED RESULTS  (this is your defensible sample)")
    print("=" * 70)
    print(f"Total trades:   {stats['n_trades']}")
    print(f"Win rate:       {stats['win_rate']:.1%}")
    print(f"Avg winning R:  {stats['avg_win_r']:.2f}")
    print(f"Avg losing R:   {stats['avg_loss_r']:.2f}")
    print(f"Expectancy:     {stats['expectancy_r']:+.3f}R per trade")
    print(f"Best / worst:   {stats['best_trade_r']:+.2f}R / {stats['worst_trade_r']:+.2f}R")

    print("\nPer-ticker breakdown:")
    print(per_ticker.to_string(index=False))

    print("\n" + "=" * 70)
    print("STAGE 2: Monte Carlo (bootstrapped from pooled real trades)")
    print("=" * 70)

    r_multiples = pooled["r_multiple"].values
    f_star = kelly_fraction(stats["win_rate"], stats["avg_win_r"], stats["avg_loss_r"])

    print(f"\nKelly-optimal risk fraction: {f_star:.2%}")
    if f_star <= 0:
        print("  -> Negative edge: Kelly says do not trade this system as-is.")
        print("     That is a legitimate finding. Report it honestly.")
    print(f"Your current risk per trade: {CURRENT_RISK:.2%}")

    sweep = sweep_risk_levels(r_multiples, RISK_LEVELS, n_paths=N_PATHS,
                              n_trades=N_TRADES_PER_PATH,
                              ruin_threshold=RUIN_THRESHOLD, seed=42)
    sweep.to_csv(f"{OUTPUT_DIR}/risk_sweep_summary.csv", index=False)

    # headline numbers -- these are what go on your resume
    at_1pct = sweep.iloc[(sweep["risk_per_trade"] - 0.01).abs().argmin()]
    at_2pct = sweep.iloc[(sweep["risk_per_trade"] - 0.02).abs().argmin()]
    print(f"\nRisk of ruin at 1% risk/trade: {at_1pct['risk_of_ruin']:.1%}")
    print(f"Risk of ruin at 2% risk/trade: {at_2pct['risk_of_ruin']:.1%}")
    print(f"Median max drawdown at 1%:     {at_1pct['median_max_drawdown']:.1%}")

    sample_equity = simulate_paths(r_multiples, CURRENT_RISK, n_paths=200,
                                   n_trades=N_TRADES_PER_PATH, seed=7)
    make_plots(sweep, sample_equity, f_star, stats, pooled)

    print(f"\nDone. CSVs and charts in ./{OUTPUT_DIR}/")


def make_plots(sweep, sample_equity, f_star, stats, pooled):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    ax.plot(sweep["risk_per_trade"] * 100, sweep["risk_of_ruin"] * 100, marker="o", color="#1f4e79")
    if f_star > 0:
        ax.axvline(f_star * 100, color="red", ls="--", label=f"Kelly-optimal ({f_star:.1%})")
    ax.axvline(CURRENT_RISK * 100, color="green", ls="--", label=f"Current ({CURRENT_RISK:.1%})")
    ax.set_xlabel("Risk per trade (%)")
    ax.set_ylabel(f"P(drawdown > {int((1-RUIN_THRESHOLD)*100)}%) (%)")
    ax.set_title("Risk of Ruin vs. Position Size")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(sweep["risk_per_trade"] * 100, sweep["median_terminal_equity"], marker="o", color="#2e7d32")
    ax.axhline(1.0, color="gray", ls=":")
    ax.set_xlabel("Risk per trade (%)")
    ax.set_ylabel(f"Median terminal equity ({N_TRADES_PER_PATH} trades)")
    ax.set_title("Median Outcome vs. Position Size")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for i in range(min(100, sample_equity.shape[0])):
        ax.plot(sample_equity[i], color="steelblue", alpha=0.08)
    ax.plot(np.median(sample_equity, axis=0), color="black", lw=2, label="Median path")
    ax.set_xlabel("Trade number"); ax.set_ylabel("Equity (x start)")
    ax.set_title(f"Simulated Equity Curves at {CURRENT_RISK:.1%} Risk/Trade")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.hist(pooled["r_multiple"], bins=30, color="#6a4c93", edgecolor="white")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("R-multiple"); ax.set_ylabel("Trades")
    ax.set_title(f"Empirical R-Multiples (n={stats['n_trades']} pooled trades)")
    ax.grid(alpha=0.3)

    fig.suptitle("Fibonacci Strategy Backtest -> Monte Carlo Risk Analysis (pooled basket)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{OUTPUT_DIR}/summary_dashboard.png", dpi=150)


if __name__ == "__main__":
    main()
