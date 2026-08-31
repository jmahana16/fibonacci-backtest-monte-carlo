"""
monte_carlo.py

Vectorized Monte Carlo engine for trade-sequence risk simulation.

Instead of assuming a win rate and fixed R-multiples (like the original
Excel model), this version BOOTSTRAPS from the actual empirical R-multiples
produced by the Fibonacci strategy backtest -- i.e. it resamples real
observed trade outcomes with replacement. This is a more defensible way to
simulate "what if I traded this same edge many more times," since it
doesn't assume any particular distribution shape for returns.

Also computes the Kelly-optimal risk fraction from the empirical stats and
compares it against a swept range of risk-per-trade values.
"""

import numpy as np
import pandas as pd


def kelly_fraction(win_rate: float, avg_win_r: float, avg_loss_r: float) -> float:
    """
    Kelly criterion for an R-multiple betting system:
        f* = p - q / b
    where p = win probability, q = 1 - p, b = payoff ratio = avg_win_r / avg_loss_r
    Returns the fraction of capital to risk per trade. Can be negative
    (meaning the edge is negative and you shouldn't trade this system at all).
    """
    if avg_loss_r <= 0:
        return 0.0
    p = win_rate
    q = 1 - win_rate
    b = avg_win_r / avg_loss_r
    f_star = p - q / b
    return f_star


def simulate_paths(r_multiples: np.ndarray, risk_per_trade: float,
                    n_paths: int, n_trades: int, seed: int = 0) -> np.ndarray:
    """
    Bootstraps n_paths independent equity curves of n_trades trades each,
    by resampling (with replacement) from the observed r_multiples array.

    Returns an array of shape (n_paths, n_trades + 1) of equity multipliers
    (starting at 1.0).
    """
    rng = np.random.default_rng(seed)
    sampled_r = rng.choice(r_multiples, size=(n_paths, n_trades), replace=True)

    # Each trade multiplies equity by (1 + risk_per_trade * R)
    # Floor each per-trade multiplier at 0 (can't lose more than 100% of the
    # risked amount on a single trade in this simplified model).
    per_trade_mult = np.maximum(1 + risk_per_trade * sampled_r, 0.0)

    equity = np.ones((n_paths, n_trades + 1))
    equity[:, 1:] = np.cumprod(per_trade_mult, axis=1)
    return equity


def risk_of_ruin(equity_paths: np.ndarray, ruin_threshold: float = 0.5) -> float:
    """
    Fraction of paths where equity ever drops below ruin_threshold
    (e.g. 0.5 = lost 50% of starting capital at some point).
    """
    min_equity_per_path = equity_paths.min(axis=1)
    return float((min_equity_per_path < ruin_threshold).mean())


def max_drawdown_distribution(equity_paths: np.ndarray) -> np.ndarray:
    """
    Returns an array of shape (n_paths,) with each path's max drawdown
    (as a positive fraction, e.g. 0.35 = -35% max drawdown).
    """
    running_max = np.maximum.accumulate(equity_paths, axis=1)
    drawdown = (running_max - equity_paths) / running_max
    return drawdown.max(axis=1)


def sweep_risk_levels(r_multiples: np.ndarray, risk_levels: np.ndarray,
                       n_paths: int, n_trades: int, ruin_threshold: float = 0.5,
                       seed: int = 0) -> pd.DataFrame:
    """
    For each risk-per-trade value in risk_levels, runs the simulation and
    returns summary stats as a DataFrame -- this is what gets plotted as
    the risk-of-ruin curve.
    """
    rows = []
    for i, risk in enumerate(risk_levels):
        equity = simulate_paths(r_multiples, risk, n_paths, n_trades, seed=seed + i)
        terminal_equity = equity[:, -1]
        rows.append({
            "risk_per_trade": risk,
            "risk_of_ruin": risk_of_ruin(equity, ruin_threshold),
            "median_terminal_equity": np.median(terminal_equity),
            "mean_terminal_equity": terminal_equity.mean(),
            "median_max_drawdown": np.median(max_drawdown_distribution(equity)),
            "prob_profitable": float((terminal_equity > 1.0).mean()),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Quick smoke test with a synthetic edge: 50% win rate, 2R avg win, 1R avg loss
    rng = np.random.default_rng(1)
    wins = rng.choice([2.0], size=500)
    losses = rng.choice([-1.0], size=500)
    r = np.concatenate([wins, losses])

    f_star = kelly_fraction(0.5, 2.0, 1.0)
    print(f"Kelly-optimal fraction: {f_star:.3f}")

    levels = np.arange(0.005, 0.055, 0.005)
    summary = sweep_risk_levels(r, levels, n_paths=5000, n_trades=200)
    print(summary)
