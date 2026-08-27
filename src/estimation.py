"""Estimación de mu (drift) y sigma (volatilidad) a partir de retornos log históricos."""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """Retornos logarítmicos diarios: log(P_t / P_t-1)."""
    return np.log(prices / prices.shift(1)).dropna()


def estimate_daily_params(prices: pd.Series) -> tuple[float, float]:
    """mu y sigma diarios: media y desviación típica de los retornos log históricos.

    Son los parámetros que alimentan directamente la simulación GBM (que
    trabaja en pasos diarios) — no hace falta anualizarlos para simular.
    """
    returns = log_returns(prices)
    return returns.mean(), returns.std()


def annualize(mu_daily: float, sigma_daily: float) -> tuple[float, float]:
    """Versión anualizada de mu y sigma, solo para reportar en el dashboard
    con el mismo criterio que Proyecto 1/2 (× 252 / × sqrt(252))."""
    return mu_daily * TRADING_DAYS_PER_YEAR, sigma_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
