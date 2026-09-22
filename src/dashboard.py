"""Dashboard HTML interactivo con Plotly: un único archivo autocontenido en outputs/.

Mismo sistema de diseño que Proyecto 1 y 2 (paleta ya validada con el script de
accesibilidad del skill dataviz): reutilizar los tokens de color da continuidad
visual entre proyectos del portfolio.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.simulation import N_DAYS, N_SIMULATIONS, TICKER_NAME

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE = "#2a78d6"
RED = "#e34948"

SURFACE = "#fcfcfb"
PAGE_PLANE = "#f9f9f7"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"

FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'

N_SAMPLE_PATHS = 200


def _base_layout(title: str, **extra) -> dict:
    layout = dict(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=15, color=INK_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        legend=dict(font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=50, r=30, t=50, b=40),
    )
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    axis = dict(
        gridcolor=GRIDLINE,
        gridwidth=1,
        linecolor=BASELINE,
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
        zeroline=False,
    )
    axis.update(extra)
    return axis


def _fan_chart_figure(price_paths: np.ndarray, target_price: float) -> go.Figure:
    n_days = price_paths.shape[0] - 1
    x = list(range(n_days + 1))

    # Las líneas individuales de muestra solo dan contexto visual (el percentil
    # 5/50/95 lleva la información real), así que se recortan en nº de
    # trayectorias y resolución temporal, y se combinan en un único trace
    # (separado por None) para no disparar el tamaño del HTML.
    step = max(1, n_days // 60)
    x_sample = x[::step]
    rng = np.random.default_rng(0)
    sample_cols = rng.choice(price_paths.shape[1], size=min(N_SAMPLE_PATHS, price_paths.shape[1]), replace=False)

    p5 = np.percentile(price_paths, 5, axis=1)
    p50 = np.percentile(price_paths, 50, axis=1)
    p95 = np.percentile(price_paths, 95, axis=1)

    fig = go.Figure()

    sample_x, sample_y = [], []
    for col in sample_cols:
        sample_x.extend(x_sample + [None])
        sample_y.extend(list(price_paths[::step, col]) + [None])

    fig.add_trace(
        go.Scattergl(
            x=sample_x, y=sample_y, mode="lines",
            line=dict(color=BLUE, width=0.5), opacity=0.15,
            showlegend=False, hoverinfo="skip",
        )
    )

    fig.add_trace(go.Scatter(x=x, y=p95, mode="lines", name="Percentil 95%", line=dict(color=BLUE, width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=p5, mode="lines", name="Percentil 5%", line=dict(color=BLUE, width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=p50, mode="lines", name="Mediana simulada", line=dict(color=BLUE, width=2.5)))
    fig.add_hline(y=target_price, line_color=RED, line_width=1.5, line_dash="dot",
                  annotation_text="Precio objetivo", annotation_font_color=RED)

    fig.update_layout(
        **_base_layout(
            f"Trayectorias simuladas (GBM) — {n_days} sesiones, {N_SIMULATIONS:,} trayectorias",
            xaxis=_axis(title="Sesiones desde hoy"),
            yaxis=_axis(title="Precio"),
            hovermode="closest",
            hoverlabel=dict(bgcolor=SURFACE, font=dict(color=INK_PRIMARY, family=FONT_FAMILY)),
        )
    )
    return fig


def _histogram_figure(final: np.ndarray, current_price: float, target_price: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=final, nbinsx=80, marker=dict(color=BLUE, opacity=0.8),
            hovertemplate="%{x:,.0f}<extra></extra>",
        )
    )
    fig.add_vline(x=current_price, line_color=INK_PRIMARY, line_width=1.5,
                  annotation_text="Precio actual", annotation_font_color=INK_PRIMARY)
    fig.add_vline(x=target_price, line_color=RED, line_width=1.5, line_dash="dot",
                  annotation_text="Objetivo", annotation_font_color=RED)

    fig.update_layout(
        **_base_layout(
            "Distribución de precios simulados al final del horizonte",
            xaxis=_axis(title="Precio"),
            yaxis=_axis(title="Nº de trayectorias"),
        )
    )
    return fig


def _stat_tile(label: str, value: str, sublabel: str) -> str:
    return f"""<div class="tile">
  <div class="tile-label">{label}</div>
  <div class="tile-value">{value}</div>
  <div class="tile-sublabel">{sublabel}</div>
</div>"""


def _kpi_tiles_html(current_price: float, stats: dict, target_price: float, mu_annual: float, sigma_annual: float) -> str:
    tiles = [
        _stat_tile("Precio actual", f"{current_price:,.0f}", TICKER_NAME),
        _stat_tile("Precio medio simulado", f'{stats["precio_medio_simulado"]:,.0f}', f"a {N_DAYS} sesiones"),
        _stat_tile("Probabilidad de superar objetivo", f'{stats["probabilidad_supera_objetivo"] * 100:.1f}%', f"objetivo: {target_price:,.0f}"),
        _stat_tile("Intervalo de confianza 90%", f'{stats["percentil_5"]:,.0f} — {stats["percentil_95"]:,.0f}', "percentiles 5% / 95%"),
        _stat_tile("Drift / Volatilidad anualizados", f"{mu_annual * 100:+.1f}% / {sigma_annual * 100:.1f}%", "estimados del histórico"),
    ]
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def build_dashboard(
    historical_prices: pd.Series,
    price_paths: np.ndarray,
    stats: dict,
    target_price: float,
    mu_annual: float,
    sigma_annual: float,
) -> Path:
    current_price = float(historical_prices.iloc[-1])
    final = price_paths[-1]

    fan_html = pio.to_html(
        _fan_chart_figure(price_paths, target_price), full_html=False, include_plotlyjs="cdn", config={"displaylogo": False}
    )
    hist_html = pio.to_html(
        _histogram_figure(final, current_price, target_price), full_html=False, include_plotlyjs=False, config={"displaylogo": False}
    )
    tiles_html = _kpi_tiles_html(current_price, stats, target_price, mu_annual, sigma_annual)

    run_timestamp = datetime.now().strftime("%d/%m/%Y %H:%M")

    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto 3 — Monte Carlo Price Simulator</title>
<style>
  :root {{
    --surface: {SURFACE};
    --page-plane: {PAGE_PLANE};
    --ink-primary: {INK_PRIMARY};
    --ink-secondary: {INK_SECONDARY};
    --ink-muted: {INK_MUTED};
    --gridline: {GRIDLINE};
    --border: {BORDER};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: {FONT_FAMILY};
    margin: 0;
    background: var(--page-plane);
    color: var(--ink-primary);
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 64px; }}

  .hero {{
    background: linear-gradient(135deg, #123a2e 0%, #1baf7a 100%);
    color: #ffffff;
    padding: 48px 24px 40px;
    margin-bottom: 28px;
  }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .hero h1 {{ font-size: 1.75rem; margin: 0 0 8px; font-weight: 700; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,0.85); font-size: 0.95rem; }}
  .hero .meta {{ margin-top: 18px; font-size: 0.8rem; color: rgba(255,255,255,0.65); letter-spacing: 0.02em; }}

  .tiles {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin: 0 0 28px;
  }}
  .tile {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .tile-label {{ font-size: 0.72rem; color: var(--ink-muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{
    font-size: 1.55rem; font-weight: 700; color: var(--ink-primary); margin: 6px 0 2px;
    overflow-wrap: break-word;
  }}
  .tile-sublabel {{ font-size: 0.8rem; color: var(--ink-secondary); }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 22px;
  }}
  .card h2 {{ font-size: 1.05rem; margin: 0 0 16px; color: var(--ink-primary); font-weight: 600; }}

  footer {{ text-align: center; font-size: 0.78rem; color: var(--ink-muted); padding-top: 8px; }}
</style>
</head>
<body>

<div class="hero">
  <div class="hero-inner">
    <h1>Monte Carlo Price Simulator</h1>
    <p>{N_SIMULATIONS:,} trayectorias de precio simuladas con movimiento browniano geométrico sobre {TICKER_NAME}.</p>
    <div class="meta">Horizonte: {N_DAYS} sesiones · parámetros estimados del histórico vía yfinance · Última ejecución: {run_timestamp}</div>
  </div>
</div>

<div class="wrap">

{tiles_html}

<div class="card">
  <h2>Trayectorias simuladas</h2>
  {fan_html}
</div>

<div class="card">
  <h2>Distribución de precios finales</h2>
  {hist_html}
</div>

<footer>Proyecto 3 · Roadmap Quant · Python (numpy, pandas, yfinance, Plotly)</footer>

</div>
</body>
</html>"""

    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
