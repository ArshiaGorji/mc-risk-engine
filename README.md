# Monte Carlo Market Risk Engine

Market risk engine for a €10,000,000 multi-asset model fund. It downloads real prices, simulates losses with five models, reports VaR and Expected Shortfall (ES), backtests the models, runs stress tests, compares allocations, and produces a dashboard and a PDF report.

**Research question:** do fat tails and time-varying volatility improve VaR and ES forecasts enough to justify the added complexity?

> Educational project with a model portfolio. Not investment advice.

## Answer

**Time-varying volatility: yes. Fat tails alone: only partly.**

- GARCH + t-copula has the best joint VaR/ES score at both confidence levels. It beats historical simulation and the static Student-t model significantly (Diebold-Mariano p < 0.05).
- Student-t instead of normal shocks improves the score significantly at 99%, but not at 97.5%. It does not beat plain historical simulation.
- **No model passes every test.** GARCH + t-copula still has clustered breaches and too low ES, and at 97.5% it has too many breaches (89 instead of 69).
- Historical simulation is a strong simple baseline. With a 1,000-day window it passes the 99% coverage and ES tests, but it reacts slowly.

## Key results

Prices up to 2026-12-23, 500-day lookback, 100,000 simulations. Backtest: 2,753 daily forecasts from 2016 to 2026.

| Model | 1-day 99% VaR | 1-day 99% ES | 20-day 99% VaR | 99% breaches (27.5 expected) | Kupiec p | ES test p | FZ0 score (lower is better) |
|---|---|---|---|---|---|---|---|
| Historical simulation | €183k | €226k | €670k | 36 | 0.12 | 0.02 | -3.64 |
| Parametric normal | €136k | €156k | €609k | 52 | <0.001 | <0.001 | -3.30 |
| Monte Carlo normal | €136k | €155k | €595k | 52 | <0.001 | <0.001 | -3.30 |
| Monte Carlo Student-t | €151k | €194k | €606k | 43 | 0.006 | <0.001 | -3.47 |
| **GARCH + t-copula** | **€156k** | **€201k** | **€635k** | **37** | **0.08** | **0.01** | **-3.97** |

- **Limit:** the 20-day 99% VaR uses about 30% to 34% of the 20% UCITS limit. Status: OK.
- **Risk shares:** equities are 55% of capital but 83% of normal VaR; bonds 35% and 5%; gold 10% and 12%.
- **Stress losses:** COVID crash €2.08m, 2022 rate shock €1.07m, hypothetical crash €1.99m.

![Daily P&L against VaR](outputs/charts/08_pnl_var.png)
![Breaches and traffic light](outputs/charts/09_breaches.png)
![Capital share vs risk share](outputs/charts/06_risk_shares.png)
![Stress losses](outputs/charts/10_stress.png)

Full report: [outputs/report/risk_report.pdf](outputs/report/risk_report.pdf)

## How to run

Needs Python 3.11 or newer. Run all commands in the project folder.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"

mcrisk all                          # everything, about 2 minutes
streamlit run app/dashboard.py      # dashboard
pytest && ruff check .              # checks, no internet needed
```

Single steps: `mcrisk data | risk | backtest | stress | optimize | report`. Only `data` and `all` download new prices; the other steps use the local cache.

All settings are in [config/portfolio.yaml](config/portfolio.yaml). On Windows, use a short folder path such as `C:\projects\mc-risk-engine`, because very long paths can break the installation.

**Dashboard upload:** CSV or Excel with the columns `ticker, weight, group` and optionally `name, duration`. Weights are fractions that sum to 1. Groups are `equity`, `bond` (needs a duration) or `gold`.

## Method

| Topic | Approach |
|---|---|
| Historical simulation | 500-day window; 5-day block bootstrap for 20 days |
| Parametric normal | Closed form; square-root-of-time for 20 days |
| Monte Carlo normal / Student-t | Cholesky shocks; same covariance; degrees of freedom by maximum likelihood |
| GARCH + t-copula | GARCH(1,1) with Student-t errors per asset; correlation from Kendall's tau; EWMA if a fit fails or is not stationary |
| VaR tests | Kupiec, Christoffersen, Basel traffic light |
| ES test and scores | Acerbi-Szekely Z2; quantile loss and FZ0 with Diebold-Mariano tests |
| Allocations | Minimum CVaR (linear program) and equal risk contribution; walk-forward with 10 bp costs |

Every forecast uses data up to the previous day only; a test checks this. The policy weights are fixed and never optimized.

## Data notes

- **Source:** dividend-adjusted closes from Yahoo Finance. All tickers are priced in EUR.
- **Start date 2014-03-01:** earlier dividend records are missing for some funds, which creates false losses on ex-dividend days.
- **Missing days:** Yahoo's daily feed lacks 2025-10-24, 2026-12-18 and 2026-12-21. The loader fills such gaps with the last hourly price and logs it. Without this, one return covers several days and the GARCH VaR rises from €156k to €192k.
- **Failed download:** the run uses `data/prices.csv` if you provide one, otherwise it stops with an error. It never uses synthetic prices.

## Limitations

- One portfolio and one market history. 99% breaches are rare, so the tests have limited power.
- The 20-day VaR is not backtested, because overlapping periods break the independence assumption.
- 2008 is not in the stress tests, because the data starts in 2014.
- The hypothetical scenario uses duration only: no convexity, credit spreads or liquidity effects.
- Xetra closes before the US market, so US moves partly appear one day later.
- EWMA replaced about 4% of the GARCH fits in the backtest.
- Results are identical for the same cached prices. Each new Yahoo download differs by about 0.0001%, which can move simulated values within their standard error.

## Structure

```
mc-risk-engine/
├── config/portfolio.yaml        # all settings
├── src/mcrisk/
│   ├── config.py                # validated settings
│   ├── cli.py                   # commands
│   ├── pipeline.py              # connects the steps
│   ├── data/                    # loader, cleaning, quality
│   ├── models/                  # five models, one interface
│   ├── risk/                    # measures, contributions, limits, convergence, analysis
│   ├── backtest/                # engine, tests, scores, summary
│   ├── stress/                  # scenarios
│   ├── optimize/                # min_cvar, risk_parity, walk_forward
│   └── reporting/               # charts, interactive, findings, pdf, storage, style
├── app/dashboard.py             # Streamlit dashboard
├── tests/                       # offline tests with reference values
├── data/                        # local price cache (not in git)
├── outputs/                     # tables, charts, report
├── pyproject.toml
└── README.md
```
