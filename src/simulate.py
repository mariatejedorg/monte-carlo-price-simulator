"""Simulación de trayectorias de precio con movimiento browniano geométrico (GBM),
vectorizada con NumPy: cero bucles for/while en Python puro sobre días o
trayectorias, tal y como exige el roadmap (por rendimiento con miles de simulaciones).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.simulation import N_DAYS, N_SIMULATIONS, RANDOM_SEED


def simulate_gbm(
    last_price: float,
    mu_daily: float,
    sigma_daily: float,
    n_days: int = N_DAYS,
    n_simulations: int = N_SIMULATIONS,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Genera `n_simulations` trayectorias de `n_days` sesiones bajo GBM:

        P_t = P_0 * exp( cumsum( (mu - sigma^2/2)*dt + sigma*sqrt(dt)*Z ) ),  Z ~ N(0,1)

    dt = 1 (un día = un paso), por eso mu_daily/sigma_daily ya están en la
    escala correcta sin necesidad de dividir entre 252.

    Devuelve una matriz (n_days + 1, n_simulations): la fila 0 es el precio
    actual replicado en todas las columnas, y cada columna es una trayectoria.
    """
    rng = np.random.default_rng(seed)

    z = rng.standard_normal(size=(n_days, n_simulations))
    daily_log_returns = (mu_daily - 0.5 * sigma_daily**2) + sigma_daily * z
    cumulative_log_returns = np.cumsum(daily_log_returns, axis=0)

    price_paths = last_price * np.exp(cumulative_log_returns)
    initial_row = np.full((1, n_simulations), last_price)
    return np.vstack([initial_row, price_paths])
