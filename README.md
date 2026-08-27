# 🎲 Proyecto 3 — Monte Carlo Price Simulator

> Simular miles de futuros posibles de un activo con movimiento browniano geométrico, vectorizado con NumPy — el puente entre probabilidad/estadística y finanzas cuantitativas.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-vectorizado-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-datos%20de%20mercado-blueviolet)

---

## Qué hace

Estima el drift (μ) y la volatilidad (σ) de un activo a partir de su histórico de precios, y simula **10.000 trayectorias futuras** con movimiento browniano geométrico (GBM) — íntegramente vectorizado con NumPy, sin ningún bucle `for`/`while` en Python puro sobre días o trayectorias. A partir de esas simulaciones calcula la distribución de precios a N sesiones vista, la probabilidad de superar un precio objetivo, y un intervalo de confianza.

## Vista previa del dashboard

| Trayectorias simuladas (fan chart) | Distribución de precios finales |
|---|---|
| ![Fan chart](outputs/fan_chart.png) | ![Histograma](outputs/histograma_precios_finales.png) |

La versión interactiva completa está en [`outputs/dashboard.html`](outputs/dashboard.html): ábrelo con doble clic, no necesita servidor.

## Estructura del proyecto

Misma filosofía que el [Proyecto 2](../proyecto-2-momentum-backtest) (parámetros en `config/`, `src/` organizado por etapas), aquí reflejando el flujo propio de una simulación Monte Carlo:

```
proyecto-3-monte-carlo/
├── README.md
├── requirements.txt
├── config/
│   └── simulation.py     <- ticker, horizonte, nº de trayectorias, precio objetivo, semilla
├── data/                 <- caché de precios descargados (prices.csv)
├── notebooks/            <- exploración en Jupyter
├── src/
│   ├── data.py             <- descarga y caché de precios (yfinance)
│   ├── estimation.py        <- estima mu y sigma a partir de retornos log históricos
│   ├── simulate.py           <- núcleo GBM vectorizado con NumPy (sin bucles)
│   ├── analysis.py            <- distribución de precios, probabilidad de superar un objetivo, percentiles
│   ├── visualize.py            <- gráficos estáticos (matplotlib): fan chart + histograma
│   ├── dashboard.py             <- dashboard interactivo (Plotly) -> outputs/dashboard.html
│   └── main.py                   <- orquesta el pipeline
└── outputs/              <- gráficos y dashboard generados
```

## Cómo ejecutarlo

```bash
python -m venv venv
source venv/bin/activate  # en Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

Al terminar, la consola imprime los parámetros estimados y el resumen de la simulación, y se generan en `outputs/`: `fan_chart.png`, `histograma_precios_finales.png` y `dashboard.html`.

### Nota sobre certificados SSL
Mismo mecanismo que en los Proyectos 1 y 2: si `yfinance` falla con `CERTIFICATE_VERIFY_FAILED` (típico con antivirus que inspeccionan el tráfico HTTPS, p. ej. Norton), `src/data.py` usa automáticamente un bundle de certificados local en `.certs/cacert.pem` si existe.

## El modelo: movimiento browniano geométrico

```
P_t = P_0 · exp( cumsum( (μ − σ²/2)·dt + σ·√dt·Z ) ),   Z ~ N(0,1)
```

- **μ y σ** se estiman a partir de los retornos logarítmicos diarios del histórico (media y desviación típica) — misma fórmula que en el Proyecto 1/2.
- **dt = 1** (un paso = una sesión), así que μ y σ ya están en la escala diaria correcta.
- Todo el ruido aleatorio se genera de una sola vez con `np.random.default_rng(seed).standard_normal(size=(n_días, n_simulaciones))`, y las trayectorias se acumulan con `np.cumsum` — un único array de operaciones NumPy, cero bucles.
- La semilla aleatoria está fijada (`config/simulation.py`) para que el resultado sea reproducible entre ejecuciones.

## Resultados
_(sobre los últimos ~3 años de histórico, simulación a 252 sesiones = ~1 año)_

| | Valor |
|---|---|
| Precio actual (IBEX 35) | 20.131 |
| μ anualizado (drift estimado) | +24.8% |
| σ anualizado (volatilidad estimada) | 15.2% |
| Precio objetivo (+10%) | 22.145 |
| Precio medio simulado a 1 año | 25.835 |
| Intervalo de confianza 90% (percentiles 5-95%) | 19.813 — 32.826 |
| Probabilidad de superar el objetivo | 82.6% |

## Conclusiones clave

- El **drift estimado** (+24.8% anualizado) es simplemente la continuación estadística de la tendencia alcista reciente del IBEX — el modelo no "sabe" nada del futuro, solo proyecta hacia delante el comportamiento histórico reciente. Es la limitación más importante de un GBM: asume que μ y σ son **constantes** en el tiempo, algo que rara vez es cierto en mercados reales (los regímenes de volatilidad cambian, las tendencias se revierten).
- El intervalo de confianza al 90% es muy amplio (19.813 — 32.826, más de 13.000 puntos de rango) para un horizonte de solo un año — esto ilustra bien por qué la simulación de riesgo **no es una predicción de precio**: no dice "el IBEX estará en X", dice "bajo estos supuestos, este es el abanico plausible de resultados y sus probabilidades relativas".
- Con estos parámetros, el modelo asigna un 82.6% de probabilidad de superar el +10% en un año — una cifra útil como referencia de riesgo/probabilidad, pero que cambiaría sustancialmente si μ o σ se hubieran estimado sobre otro periodo histórico (sensibilidad que conviene mencionar en entrevista: el resultado depende por completo de la ventana de estimación elegida).

## Conceptos para poder explicar en entrevista

- **Supuestos del GBM**: retornos log-normales, volatilidad constante, sin saltos ni colas gruesas — y por qué esos supuestos fallan en eventos de estrés de mercado.
- **Por qué se vectoriza con NumPy**: generar 10.000 × 252 números aleatorios y acumularlos con bucles `for` en Python puro sería órdenes de magnitud más lento que una operación matricial de NumPy sobre todo el array a la vez.
- **Simulación de riesgo vs. predicción**: una simulación Monte Carlo no predice un precio, describe una distribución de resultados posibles bajo unos supuestos concretos — la diferencia es crítica y es una pregunta clásica de entrevista.
