# 🎲 Monte Carlo Price Simulator

> Simulating thousands of possible futures for an asset with geometric Brownian motion, vectorized with NumPy — the bridge between probability/statistics and quantitative finance.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorized-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-market%20data-blueviolet)
![tests](https://github.com/mariatejedorg/monte-carlo-price-simulator/actions/workflows/tests.yml/badge.svg)

---

## What it does

Estimates an asset's drift (μ) and volatility (σ) from its price history, and simulates **10,000 future paths** with geometric Brownian motion (GBM) — entirely vectorized with NumPy, with no `for`/`while` loop in plain Python over days or paths. From those simulations it computes the price distribution N sessions ahead, the probability of exceeding a target price, and a confidence interval.

## Dashboard preview

| Simulated paths (fan chart) | Final price distribution |
|---|---|
| ![Fan chart](outputs/fan_chart.png) | ![Histogram](outputs/histograma_precios_finales.png) |

The full interactive version is in [`outputs/dashboard.html`](outputs/dashboard.html): just double-click to open it, no server required.

## Project structure

Same philosophy as [Momentum Backtest](https://github.com/mariatejedorg/momentum-backtest) (parameters in `config/`, `src/` organized by stage), here reflecting the flow of a Monte Carlo simulation:

```
monte-carlo-price-simulator/
├── README.md
├── requirements.txt
├── config/
│   └── simulation.py     <- ticker, horizon, number of paths, target price, seed
├── data/                 <- cached downloaded prices (prices.csv)
├── notebooks/            <- Jupyter exploration
├── src/
│   ├── data.py             <- price download & caching (yfinance)
│   ├── estimation.py        <- estimates mu and sigma from historical log returns
│   ├── simulate.py           <- vectorized GBM core with NumPy (no loops)
│   ├── analysis.py            <- price distribution, target-price probability, percentiles
│   ├── visualize.py            <- static charts (matplotlib): fan chart + histogram
│   ├── dashboard.py             <- interactive dashboard (Plotly) -> outputs/dashboard.html
│   └── main.py                   <- orchestrates the pipeline
└── outputs/              <- generated charts and dashboard
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

On completion, the console prints the estimated parameters and the simulation summary, and the following are generated in `outputs/`: `fan_chart.png`, `histograma_precios_finales.png` and `dashboard.html`.

### A note on SSL certificates
Same mechanism as in Market Data Analytics and Momentum Backtest: if `yfinance` fails with `CERTIFICATE_VERIFY_FAILED` (typical with antivirus software that inspects HTTPS traffic, e.g. Norton), `src/data.py` automatically uses a local certificate bundle at `.certs/cacert.pem` if present.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They check the simulation against the closed-form lognormal results (mean and variance of the log price, expected price, median, probability of ending above a target), reproducibility by seed, and the estimation of the parameters. The tests run offline on synthetic data: they never download anything and never write into `outputs/` or `data/`.

## The model: geometric Brownian motion

```
P_t = P_0 · exp( cumsum( (μ − σ²/2)·dt + σ·√dt·Z ) ),   Z ~ N(0,1)
```

- **σ** is the standard deviation of historical daily log returns. **μ is not their mean**: in a GBM the mean daily log return is μ − σ²/2, so μ = mean log return + σ²/2. The simulation then subtracts σ²/2 again inside the exponent, which brings the simulated paths back to exactly the historical log drift.
- **dt = 1** (one step = one session), so μ and σ are already on the correct daily scale.
- All the random noise is generated in a single call with `np.random.default_rng(seed).standard_normal(size=(n_days, n_simulations))`, and the paths are accumulated with `np.cumsum` — a single array of NumPy operations, zero loops.
- The random seed is fixed (`config/simulation.py`) so the result is reproducible across runs.

## Correction (December 2026)

The first version estimated μ as the plain mean of the daily log returns and then passed it to the GBM formula, which subtracts σ²/2. But that mean already *is* μ − σ²/2, so the Itô correction was applied twice and every simulated path grew σ²/2 per day (1.2 points a year here) slower than the history it was estimated from. The estimator now adds σ²/2 back. On the same cached data (IBEX 35 to 25 September 2026), the annualized drift moves from +24.39% to +25.56%, the mean simulated price from 25,177 to 25,472, and the probability of exceeding the target from 81.9% to 83.7%. The conclusions do not change; the numbers were slightly pessimistic. A test now checks that the simulation reproduces the historical log drift.

The numbers previously published in this README (current price 20,131) came from an earlier run than the cached data; the table below is the corrected run on that cached data.

## Results
_(IBEX 35, about 3 years of history to 25 September 2026; 10,000 paths of 252 sessions, about one year ahead)_

| | Value |
|---|---|
| Current price (IBEX 35) | 19,700 |
| Annualized μ (estimated drift) | +25.6% |
| Annualized σ (estimated volatility) | 15.3% |
| Target price (+10%) | 21,670 |
| Mean simulated price at 1 year | 25,472 |
| 90% confidence interval (5th-95th percentile) | 19,525 — 32,378 |
| Probability of exceeding the target | 83.7% |

## Key findings

- The **estimated drift** (+25.6% annualized) is simply the statistical continuation of the IBEX's recent uptrend — the model doesn't "know" anything about the future, it only projects recent historical behavior forward. This is the most important limitation of a GBM: it assumes μ and σ are **constant** over time, which is rarely true in real markets (volatility regimes change, trends reverse).
- The 90% confidence interval is very wide (19,525 — 32,378, a range of almost 13,000 points) for a one-year horizon — this nicely illustrates why a risk simulation **is not a price prediction**: it doesn't say "the IBEX will be at X," it says "under these assumptions, this is the plausible range of outcomes and their relative probabilities."
- With these parameters, the model assigns an 83.7% probability of exceeding +10% in a year — a useful reference figure for risk/probability, but one that would change substantially if μ or σ had been estimated over a different historical window (a sensitivity worth mentioning in an interview: the result depends entirely on the chosen estimation window).

## Concepts to be able to explain in an interview

- **Why the mean log return is μ − σ²/2, not μ (the Itô correction)**: the logarithm is concave, so the mean of log returns is below the log of the mean gross return (Jensen's inequality). A +10% day and a −10% day average 0% in simple terms but lose money (1.1 × 0.9 = 0.99). Estimating μ from log returns therefore needs +σ²/2, and forgetting it, or applying it twice, biases every simulated price.
- **GBM assumptions**: log-normal returns, constant volatility, no jumps or fat tails — and why those assumptions break down during market stress events.
- **Why it's vectorized with NumPy**: generating 10,000 × 252 random numbers and accumulating them with `for` loops in plain Python would be orders of magnitude slower than a single NumPy array operation over the whole array at once.
- **Risk simulation vs. prediction**: a Monte Carlo simulation doesn't predict a price, it describes a distribution of possible outcomes under specific assumptions — the distinction is critical and a classic interview question.
