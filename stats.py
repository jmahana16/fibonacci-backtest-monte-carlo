"""
stats.py

Significance testing on the pooled trade log produced by main.py.
Run after main.py:   python stats.py
"""

import numpy as np
import pandas as pd
from scipy import stats


def significance_report(path="output/pooled_trade_log.csv"):
    r = pd.read_csv(path)["r_multiple"].values

    t_stat, p_val = stats.ttest_1samp(r, 0.0)
    se = r.std(ddof=1) / np.sqrt(len(r))

    wins, losses = r[r > 0], r[r <= 0]
    avg_win, avg_loss = wins.mean(), abs(losses.mean())
    breakeven = avg_loss / (avg_win + avg_loss)

    return {
        "n_trades": len(r),
        "win_rate": len(wins) / len(r),
        "avg_win_r": avg_win,
        "avg_loss_r": avg_loss,
        "expectancy_r": r.mean(),
        "t_stat": t_stat,
        "p_value": p_val,
        "ci_low": r.mean() - 1.96 * se,
        "ci_high": r.mean() + 1.96 * se,
        "breakeven_win_rate": breakeven,
    }


if __name__ == "__main__":
    rep = significance_report()
    print(f"n              = {rep['n_trades']}")
    print(f"win rate       = {rep['win_rate']:.1%}")
    print(f"avg win        = {rep['avg_win_r']:+.2f}R")
    print(f"avg loss       = {rep['avg_loss_r']:.2f}R")
    print(f"expectancy     = {rep['expectancy_r']:+.3f}R")
    print(f"t              = {rep['t_stat']:.2f}")
    print(f"p              = {rep['p_value']:.5f}")
    print(f"95% CI         = [{rep['ci_low']:+.3f}R, {rep['ci_high']:+.3f}R]")
    print(f"breakeven WR   = {rep['breakeven_win_rate']:.1%}  vs actual {rep['win_rate']:.1%}")
