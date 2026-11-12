"""Tests de estimación, simulación GBM y análisis, contra las fórmulas cerradas de la lognormal."""

import math

import numpy as np
import pandas as pd
import pytest

from analysis import confidence_interval, final_prices, probability_above, summary_stats
from estimation import annualize, estimate_daily_params, log_returns
from simulate import simulate_gbm

MU, SIGMA = 0.0005, 0.012  # parámetros diarios del GBM usados en los tests


def _paths(n_days: int = 252, n_simulations: int = 40_000, seed: int = 1) -> np.ndarray:
    return simulate_gbm(100.0, MU, SIGMA, n_days=n_days, n_simulations=n_simulations, seed=seed)


# -------------------------------------------------------------- estimación
def test_log_returns_match_the_hand_computed_case():
    returns = log_returns(pd.Series([100.0, 110.0, 121.0]))

    assert returns.tolist() == pytest.approx([np.log(1.1), np.log(1.1)])


def test_estimated_params_are_the_mean_and_std_of_the_log_returns():
    prices = pd.Series([100.0, 102.0, 101.0, 105.0, 103.0])
    expected = np.log(prices / prices.shift(1)).dropna()

    mu, sigma = estimate_daily_params(prices)

    assert mu == pytest.approx(expected.mean())
    assert sigma == pytest.approx(expected.std())


def test_sigma_is_recovered_from_a_long_simulated_history():
    history = pd.Series(_paths(n_days=20_000, n_simulations=1)[:, 0])

    _, sigma = estimate_daily_params(history)

    assert sigma == pytest.approx(SIGMA, rel=0.02)


def test_annualize_uses_252_days_and_its_square_root():
    mu_annual, sigma_annual = annualize(0.001, 0.01)

    assert mu_annual == pytest.approx(0.252)
    assert sigma_annual == pytest.approx(0.01 * np.sqrt(252))


# -------------------------------------------------------------- simulación
def test_paths_have_one_row_per_day_plus_the_starting_price():
    paths = simulate_gbm(50.0, MU, SIGMA, n_days=30, n_simulations=7, seed=0)

    assert paths.shape == (31, 7)
    assert (paths[0] == 50.0).all()
    assert (paths > 0).all()  # un GBM nunca cruza el cero


def test_the_same_seed_reproduces_the_same_paths_and_another_seed_does_not():
    assert np.array_equal(_paths(seed=42, n_simulations=100), _paths(seed=42, n_simulations=100))
    assert not np.array_equal(_paths(seed=42, n_simulations=100), _paths(seed=43, n_simulations=100))


def test_zero_volatility_gives_the_deterministic_exponential_path():
    paths = simulate_gbm(100.0, 0.001, 0.0, n_days=10, n_simulations=3, seed=0)

    assert paths[:, 0] == pytest.approx(100.0 * np.exp(0.001 * np.arange(11)))


def test_log_of_final_price_has_the_closed_form_mean_and_variance():
    # ln(P_T/P_0) ~ Normal( (mu - sigma^2/2) T , sigma^2 T )
    n_days = 252
    log_growth = np.log(_paths(n_days=n_days)[-1] / 100.0)

    assert log_growth.mean() == pytest.approx((MU - 0.5 * SIGMA**2) * n_days, abs=0.004)
    assert log_growth.var() == pytest.approx(SIGMA**2 * n_days, rel=0.03)


def test_expected_final_price_grows_at_the_arithmetic_drift():
    # E[P_T] = P_0 * exp(mu * T): el término -sigma^2/2 desaparece al tomar la esperanza.
    n_days = 252
    final = _paths(n_days=n_days)[-1]

    assert final.mean() == pytest.approx(100.0 * np.exp(MU * n_days), rel=0.01)


def test_median_final_price_is_below_the_mean():
    # La lognormal es asimétrica: mediana = P_0 exp((mu - sigma^2/2)T) < media.
    n_days = 252
    final = _paths(n_days=n_days)[-1]

    assert np.median(final) == pytest.approx(100.0 * np.exp((MU - 0.5 * SIGMA**2) * n_days), rel=0.01)
    assert np.median(final) < final.mean()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "estimate_daily_params devuelve la media de los retornos log, que ya estima "
        "(mu - sigma^2/2); simulate_gbm le resta sigma^2/2 otra vez. La simulación crece "
        "sigma^2/2 por día menos que el histórico del que salió. Ver Hallazgos (H2)."
    ),
)
def test_simulating_with_estimated_params_reproduces_the_historical_log_drift():
    history = pd.Series(_paths(n_days=20_000, n_simulations=1, seed=5)[:, 0])
    mu_hat, sigma_hat = estimate_daily_params(history)

    simulated = simulate_gbm(100.0, mu_hat, sigma_hat, n_days=252, n_simulations=40_000, seed=6)
    simulated_daily_log_drift = np.log(simulated[-1] / 100.0).mean() / 252

    # Sin sesgo coincidirían salvo error de Monte Carlo (~0.000004); el sesgo es sigma^2/2 = 0.00007.
    assert simulated_daily_log_drift == pytest.approx(mu_hat, abs=2e-5)


# ----------------------------------------------------------------- análisis
def test_final_prices_is_the_last_row():
    paths = np.array([[1.0, 1.0], [2.0, 3.0], [4.0, 9.0]])

    assert final_prices(paths).tolist() == [4.0, 9.0]


def test_probability_above_is_the_share_of_paths_ending_higher():
    final = np.array([90.0, 100.0, 110.0, 120.0])

    assert probability_above(final, 100.0) == 0.5  # estrictamente por encima: 110 y 120
    assert probability_above(final, 0.0) == 1.0
    assert probability_above(final, 1e9) == 0.0


def test_probability_above_matches_the_lognormal_closed_form():
    # P(P_T > K) = 1 - Phi(d), con d = [ln(K/P_0) - (mu - sigma^2/2) T] / (sigma sqrt(T)).
    # Phi se escribe con la función error para no depender de scipy en este proyecto.
    n_days, target = 252, 110.0
    final = _paths(n_days=n_days)[-1]
    d = (np.log(target / 100.0) - (MU - 0.5 * SIGMA**2) * n_days) / (SIGMA * np.sqrt(n_days))
    normal_cdf = 0.5 * (1 + math.erf(d / math.sqrt(2)))

    assert probability_above(final, target) == pytest.approx(1 - normal_cdf, abs=0.01)


def test_confidence_interval_brackets_ninety_percent_of_the_paths():
    final = _paths()[-1]
    lower, upper = confidence_interval(final)

    assert lower < np.median(final) < upper
    assert ((final >= lower) & (final <= upper)).mean() == pytest.approx(0.90, abs=0.001)


def test_summary_stats_is_consistent_with_its_parts():
    final = _paths(n_simulations=5_000)[-1]
    stats = summary_stats(final, target_price=110.0)

    assert stats["precio_medio_simulado"] == pytest.approx(final.mean())
    assert stats["precio_mediano_simulado"] == pytest.approx(np.median(final))
    assert (stats["percentil_5"], stats["percentil_95"]) == confidence_interval(final)
    assert stats["probabilidad_supera_objetivo"] == probability_above(final, 110.0)
