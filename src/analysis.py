"""Análisis de la distribución de precios simulados: probabilidades y percentiles."""

import numpy as np


def final_prices(price_paths: np.ndarray) -> np.ndarray:
    """Precio de cada trayectoria en el último día simulado."""
    return price_paths[-1]


def probability_above(final: np.ndarray, target_price: float) -> float:
    """Proporción de trayectorias simuladas que terminan por encima del precio objetivo."""
    return float((final > target_price).mean())


def confidence_interval(final: np.ndarray, lower: float = 5, upper: float = 95) -> tuple[float, float]:
    """Percentiles 5%-95% (por defecto) de los precios finales simulados."""
    return float(np.percentile(final, lower)), float(np.percentile(final, upper))


def summary_stats(final: np.ndarray, target_price: float) -> dict:
    lower, upper = confidence_interval(final)
    return {
        "precio_medio_simulado": float(final.mean()),
        "precio_mediano_simulado": float(np.median(final)),
        "percentil_5": lower,
        "percentil_95": upper,
        "probabilidad_supera_objetivo": probability_above(final, target_price),
    }
