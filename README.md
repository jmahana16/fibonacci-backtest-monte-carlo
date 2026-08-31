# Fibonacci Retracement Strategy — Backtest & Monte Carlo Risk Engine

A statistical test of one of the most widely-used retail trading strategies, and a
bootstrap Monte Carlo engine for quantifying position-sizing risk.

**Result: the strategy was rejected.** Across 238 trades on 10 large-cap US equities
over 12 years, expectancy was **−0.259R per trade** (p = 0.00016, 95% CI entirely below
zero). The failure is explainable from the strategy's own geometry, not just from the
data — see [Why it failed](#why-it-failed).

---

## Contents

| File | Purpose |
|---|---|
| `data.py` | Loads daily OHLCV data via `yfinance`, with a deterministic synthetic fallback so the pipeline runs offline |
| `fibonacci_strategy.py` | Swing-point detection, entry/exit rules, trade-log generation |
| `monte_carlo.py` | Bootstrap resampling, risk-of-ruin, drawdown distributions, Kelly criterion |
| `stats.py` | Significance testing on the pooled trade log |
| `main.py` | Runs the full pipeline across a basket of tickers and writes results |
| `output/` | Trade logs, risk sweep, and the summary chart from the latest run |

---

## Running it

```bash
pip install -r requirements.txt
python main.py
```

Tickers, date range, and risk-per-trade are configured at the top of `main.py`.

---

## The strategy under test

Fully mechanical — no discretionary judgment at any point.

| Component | Rule |
|---|---|
| Trend filter | Long only, and only when 50-day EMA > 200-day EMA |
| Swing points | High/Low is the extremum over a 10-bar window either side |
| Entry | Price retraces to the 61.8% level of a swing low→high move and closes back above it |
| Stop | The anchoring swing low |
| Target | The anchoring swing high |
| Time exit | Close after 60 bars if neither stop nor target is hit |
| Costs | 0.02R deducted from every trade |

Results are measured in **R-multiples**, where 1R is the amount risked:

```
R = (exit_price − entry_price) / (entry_price − stop_price)
```

This normalises across tickers and separates strategy quality from position sizing.

---

## Results

**Universe:** AAPL, MSFT, NVDA, GOOGL, AMZN, META, AVGO, COST, PEP, ADBE
**Period:** 2012–2024 (~3,018 trading days per ticker)

| Metric | Value |
|---|---|
| Total trades | 238 |
| Win rate | 35.3% |
| Average win | +1.11R |
| Average loss | −1.01R |
| **Expectancy** | **−0.259R** |
| t-statistic | −3.84 |
| **p-value** | **0.00016** |
| 95% CI on expectancy | [−0.391R, −0.127R] |

Eight of ten tickers were negative. The two positives (AMZN +0.136R, META +0.012R) are
consistent with dispersion across ten tests rather than a persistent edge.

| Ticker | Trades | Win rate | Expectancy |
|---|---|---|---|
| AAPL | 20 | 25.0% | −0.389R |
| MSFT | 28 | 35.7% | −0.320R |
| NVDA | 27 | 33.3% | −0.297R |
| GOOGL | 24 | 33.3% | −0.271R |
| AMZN | 22 | 50.0% | +0.136R |
| META | 22 | 50.0% | +0.012R |
| AVGO | 24 | 33.3% | −0.347R |
| COST | 23 | 43.5% | −0.073R |
| PEP | 23 | 21.7% | −0.554R |
| ADBE | 25 | 28.0% | −0.438R |

### Monte Carlo risk analysis

10,000 bootstrapped equity paths of 200 trades each, resampled from the real trade
distribution:

| Metric | Value |
|---|---|
| Kelly-optimal fraction | −23.26% (negative ⇒ do not trade) |
| P(50% drawdown) at 1% risk/trade | 15.2% |
| P(50% drawdown) at 2% risk/trade | 93.1% |
| Median max drawdown at 1% | 43.2% |

The jump from 15.2% to 93.1% between 1% and 2% risk is the core lesson:
**position sizing cannot rescue a negative edge — it only controls how fast you lose.**

![Summary dashboard](output/summary_dashboard.png)

---

## Why it failed

The most interesting result came from arithmetic rather than simulation.

Entering at the 61.8% retracement fixes the reward-to-risk ratio, because the entry
level and the stop/target distances are all functions of the same swing range:

```
range          = swing_high − swing_low
entry          = swing_high − 0.618 × range
distance to target = 0.618 × range
distance to stop   = 0.382 × range

reward : risk  = 0.618 / 0.382 = 1.618 : 1   ( = φ )
```

For a payoff ratio *b*, break-even requires `p = 1 / (1 + b)`:

```
p = 1 / 2.618 = 0.382 = 38.2%
```

**The break-even win rate for a 61.8% entry is 38.2% — itself a Fibonacci level.**
That is not coincidence: 1/(1+φ) = 1/φ² = 0.382.

The strategy realised **35.3%**, below that threshold. And because the 60-day time exit
truncated winners (realised average win 1.11R, not the theoretical 1.618R), the
*effective* break-even rose to **47.5%** — a 12.2 percentage-point shortfall.

The empirical failure and the theoretical prediction agree, which is stronger evidence
than either alone.

---

## Methodology notes

**Lookahead bias.** The backtest walks forward one bar at a time and only uses
information available at that bar. Swing points are detected with a forward-looking
window, but are only referenced after those bars have elapsed. *This is the weakest
structural guarantee in the codebase* — it holds by convention rather than by design,
and the cleanest fix is to compute swing points incrementally inside the main loop.

**Conservative fills.** When a single bar contains both stop and target, the stop is
assumed to fill first. Daily bars do not reveal intraday sequence, so the assumption
errs against the strategy.

**Bootstrap, not a parametric fit.** R-multiples are bimodal — a spike near −1R from
stops, a cluster near +1.6R from targets, and a scatter between from time exits. No
standard distribution fits, so the Monte Carlo resamples the observed outcomes directly.

---

## Limitations

1. **Survivorship bias.** The ten tickers are today's mega-caps, selected with
   hindsight. Every one rose substantially over the period, which biases *in favour*
   of a long-only strategy — and it still lost. A point-in-time universe would likely
   produce a worse result.
2. **Single parameter set.** One retracement level, one swing window, one hold limit.
   No sensitivity sweep.
3. **Correlated observations.** Large-cap US equities move together, so 238 trades are
   not 238 independent samples. The true confidence interval is wider than reported.
4. **Flat transaction cost.** 0.02R applied uniformly rather than modelled from spreads.
5. **Optimistic stop fills.** Gaps and slippage are not modelled.
6. **No benchmark.** The strategy was tested against zero, not against buy-and-hold —
   which over this period on these names would have performed extremely well.
7. **One regime.** 2012–2024 US large-cap was a strong bull market.

---

## Next steps

- Parameter sensitivity sweep across retracement levels and swing windows
- Buy-and-hold benchmark comparison
- Unit tests on the R-multiple calculation and swing detector
- O(n) swing detection via a monotonic deque
