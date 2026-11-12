"""Prueba de humo: gráficos y dashboard se generan en una carpeta temporal con datos sintéticos."""

import numpy as np
import pandas as pd
import pytest

import dashboard
import visualize
from analysis import final_prices, summary_stats
from simulate import simulate_gbm


@pytest.fixture
def inputs():
    rng = np.random.default_rng(8)
    history = pd.Series(
        10_000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, size=500))),
        index=pd.bdate_range("2023-01-02", periods=500),
    )
    current = float(history.iloc[-1])
    paths = simulate_gbm(current, 0.0004, 0.01, n_days=60, n_simulations=500, seed=1)
    target = current * 1.10
    return history, paths, summary_stats(final_prices(paths), target), target


def test_the_two_charts_are_written_to_the_outputs_folder(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    history, paths, _, target = inputs

    visualize.plot_fan_chart(history, paths, target)
    visualize.plot_final_price_histogram(final_prices(paths), float(history.iloc[-1]), target)

    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 2
    assert all(p.stat().st_size > 0 for p in pngs)


def test_the_dashboard_is_a_single_html_file(inputs, tmp_path, monkeypatch):
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)
    history, paths, stats, target = inputs

    path = dashboard.build_dashboard(history, paths, stats, target, 0.10, 0.16)

    assert path == tmp_path / "dashboard.html"
    assert path.read_text(encoding="utf-8").lstrip().lower().startswith("<!doctype html>")
