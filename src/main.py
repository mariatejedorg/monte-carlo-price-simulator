"""Punto de entrada: descarga datos, estima mu/sigma, simula GBM y genera las visualizaciones."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.simulation import TARGET_PRICE_MULTIPLIER

from analysis import final_prices, summary_stats
from data import load_or_download_prices
from dashboard import build_dashboard
from estimation import annualize, estimate_daily_params
from simulate import simulate_gbm
from visualize import plot_fan_chart, plot_final_price_histogram


def main() -> None:
    prices = load_or_download_prices()
    current_price = float(prices.iloc[-1])
    target_price = current_price * TARGET_PRICE_MULTIPLIER

    mu_daily, sigma_daily = estimate_daily_params(prices)
    mu_annual, sigma_annual = annualize(mu_daily, sigma_daily)

    price_paths = simulate_gbm(current_price, mu_daily, sigma_daily)
    final = final_prices(price_paths)
    stats = summary_stats(final, target_price)

    print("\n=== Parámetros estimados del histórico ===")
    print(f"mu diario: {mu_daily:.5f} | sigma diario: {sigma_daily:.5f}")
    print(f"mu anualizado: {mu_annual:+.2%} | sigma anualizado: {sigma_annual:.2%}")

    print("\n=== Resultado de la simulación ===")
    print(f"Precio actual: {current_price:,.2f}")
    print(f"Precio objetivo (+{(TARGET_PRICE_MULTIPLIER - 1) * 100:.0f}%): {target_price:,.2f}")
    print(f'Precio medio simulado: {stats["precio_medio_simulado"]:,.2f}')
    print(f'Intervalo de confianza 90% (percentiles 5-95): {stats["percentil_5"]:,.2f} — {stats["percentil_95"]:,.2f}')
    print(f'Probabilidad de superar el objetivo: {stats["probabilidad_supera_objetivo"]:.1%}')

    plot_fan_chart(prices, price_paths, target_price)
    plot_final_price_histogram(final, current_price, target_price)
    dashboard_path = build_dashboard(prices, price_paths, stats, target_price, mu_annual, sigma_annual)

    print(f"\nGráficos guardados en outputs/ (dashboard interactivo: {dashboard_path})")


if __name__ == "__main__":
    main()
