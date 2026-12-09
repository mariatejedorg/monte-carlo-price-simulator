"""Estimación de mu (drift) y sigma (volatilidad) a partir de retornos log históricos."""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """Retornos logarítmicos diarios: log(P_t / P_t-1)."""
    return np.log(prices / prices.shift(1)).dropna()


def estimate_daily_params(prices: pd.Series) -> tuple[float, float]:
    """mu y sigma diarios del GBM, estimados con los retornos log históricos.

    En un GBM el retorno log diario es normal con media (mu - sigma^2/2) y desviación sigma:
    la media de los retornos log NO es mu, sino mu - sigma^2/2 (la corrección de Itô; por la
    desigualdad de Jensen, la media del logaritmo es menor que el logaritmo de la media). Por
    eso mu se recupera sumándole sigma^2/2. Es la mu que espera ``simulate_gbm``, que resta
    sigma^2/2 al construir los retornos log de cada paso: con la media log sin corregir, la
    corrección se aplicaría dos veces y la simulación crecería más despacio que el histórico.

    Son los parámetros que alimentan directamente la simulación GBM (que
    trabaja en pasos diarios) — no hace falta anualizarlos para simular.
    """
    returns = log_returns(prices)
    sigma = returns.std()
    mu = returns.mean() + 0.5 * sigma**2
    return mu, sigma


def annualize(mu_daily: float, sigma_daily: float) -> tuple[float, float]:
    """Versión anualizada de mu y sigma, solo para reportar en el dashboard
    con el mismo criterio que Proyecto 1/2 (× 252 / × sqrt(252))."""
    return mu_daily * TRADING_DAYS_PER_YEAR, sigma_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
