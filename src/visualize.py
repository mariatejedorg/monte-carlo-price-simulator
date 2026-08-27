"""Visualizaciones estáticas: fan chart de trayectorias simuladas + histograma de precios finales."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.simulation import TICKER_NAME

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

N_SAMPLE_PATHS = 200  # trayectorias dibujadas individualmente (de las miles simuladas)


def plot_fan_chart(historical_prices: pd.Series, price_paths: np.ndarray, target_price: float) -> None:
    n_days = price_paths.shape[0] - 1
    future_index = range(n_days + 1)

    rng = np.random.default_rng(0)
    sample_cols = rng.choice(price_paths.shape[1], size=min(N_SAMPLE_PATHS, price_paths.shape[1]), replace=False)

    fig, ax = plt.subplots(figsize=(12, 6))

    tail = historical_prices.tail(120)
    ax.plot(range(-len(tail), 0), tail.values, color="black", linewidth=1.2, label=f"Histórico ({TICKER_NAME})")

    ax.plot(future_index, price_paths[:, sample_cols], color="tab:blue", alpha=0.05, linewidth=0.8)

    p5 = np.percentile(price_paths, 5, axis=1)
    p50 = np.percentile(price_paths, 50, axis=1)
    p95 = np.percentile(price_paths, 95, axis=1)
    ax.plot(future_index, p50, color="tab:blue", linewidth=2, label="Mediana simulada")
    ax.plot(future_index, p5, color="tab:blue", linewidth=1.2, linestyle="--", label="Percentil 5% / 95%")
    ax.plot(future_index, p95, color="tab:blue", linewidth=1.2, linestyle="--")
    ax.axhline(target_price, color="tab:red", linewidth=1.2, linestyle=":", label=f"Precio objetivo ({target_price:,.0f})")
    ax.axvline(0, color="grey", linewidth=0.8)

    ax.set_title(f"Simulación Monte Carlo (GBM) — {n_days} sesiones, {price_paths.shape[1]:,} trayectorias")
    ax.set_xlabel("Sesiones (0 = hoy)")
    ax.set_ylabel("Precio")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "fan_chart.png", dpi=150)
    plt.close(fig)


def plot_final_price_histogram(final_prices: np.ndarray, current_price: float, target_price: float) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(final_prices, bins=80, color="tab:blue", alpha=0.75)

    ax.axvline(current_price, color="black", linewidth=1.5, label=f"Precio actual ({current_price:,.0f})")
    ax.axvline(final_prices.mean(), color="tab:blue", linewidth=1.5, linestyle="--", label=f"Media simulada ({final_prices.mean():,.0f})")
    ax.axvline(target_price, color="tab:red", linewidth=1.5, linestyle=":", label=f"Precio objetivo ({target_price:,.0f})")

    ax.set_title("Distribución de precios simulados al final del horizonte")
    ax.set_xlabel("Precio")
    ax.set_ylabel("Nº de trayectorias")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "histograma_precios_finales.png", dpi=150)
    plt.close(fig)
