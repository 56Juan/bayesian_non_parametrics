# bayesian_non_parametrics
This repository contains the development of my thesis on Bayesian nonparametric models applied to functional time series. It includes theoretical foundations, computational implementations, and Bayesian inference methods. The repository is designed as a modular and extensible platform for future research and model extensions.

---

## Qué contiene esta rama

La rama `model_times_series_fd` compara **modelos clásicos de series de tiempo funcionales**: cada
día de datos es una curva $X_t(\tau)$ y la tarea es pronosticar la curva de los días siguientes.

| Etapa | Estado |
|---|---|
| Datos: descarga, limpieza e imputación de tres series | cerrada |
| Bases: B-splines, Fourier, splinets, wavelets y tramos | implementadas; se eligen en `02_modelos` |
| Análisis de las series: correlaciones y rezagos | hecho |
| Modelos: FAR, FARX y SARIMA funcional | en curso |

---

## Instalación

Requiere Python 3.12 o superior.

```bash
pip install -e ".[notebooks,tests]"
python -m pytest tests -q
```

Cada rama de la tesis vive en su propia carpeta. Si un notebook importa código viejo, hay que repetir
el `pip install` desde esta raíz.

---

## Uso rápido

```python
from model_times_series_fd.analisis import cargar_conjunto, exogenas_calendario
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.models.sarima_funcional import SARIMAFuncional
from model_times_series_fd.pipelines.etapas import evaluar_modelos, resumen_por_horizonte
from model_times_series_fd.utils.quadrature import Dominio

c = cargar_conjunto("electricidad", 0.8)            # 80 % entrenamiento, 20 % prueba
X, n, dom = c.X, c.i_ini, Dominio(c.tau)
Z = exogenas_calendario(c.unidades, ("dia",))       # día de la semana, en 0/1

modelos = {
    "persistencia": Ingenuo(dom, 1).ajustar(X[:n]),
    "FAR": FARBosq(dom, 1).ajustar(X[:n]),
    "FAR rezagos": FARBosq(dom, 7).ajustar(X[:n]),              # rezagos 1 a 7
    "FARX": FARBosq(dom, 7).ajustar(X[:n], exogenas=Z[:n]),
    "SARIMA": SARIMAFuncional(dom, (1, 0, 1), (0, 1, 1, 7)).ajustar(X[:n]),
}
ev = evaluar_modelos(modelos, X, n, dom, horizontes=(1, 7), exogenas=Z)
resumen_por_horizonte(ev, ("rmse_f", "picp"), relativas=("rmse_f",))
```

Las curvas van como filas: `X` tiene una fila por día y una columna por punto de la grilla. Todos los
modelos se ajustan con `ajustar(X)` y pronostican con `predecir(X, h)`.

---

## Datos

| Serie | Curva de cada día | Rango | Días × puntos | Fuente |
|---|---|---|---|---|
| `btc` | log del volumen de BTCUSDT cada 5 min | 2023-04-01 a 2026-08-31 | 1.249 × 288 | Binance |
| `beijing` | PM2.5 horario de la estación Wanliu | 2018-01-01 a 2026-12-07 | 3.263 × 24 | quotsoft.net |
| `electricidad` | demanda horaria de Chile, en MWh | 2018-01-01 a 2026-05-12 | 3.054 × 24 | Coordinador Eléctrico Nacional |

- Las curvas listas para usar están en `data/processed/`: `curvas_<serie>.csv` e
  `imputados_<serie>.csv` (1 = punto imputado). Los datos crudos no se suben a git.
- **Imputación:** los días con más de 75 % de datos faltantes se rellenan con los días vecinos; el
  resto, con interpolación monótona (PCHIP). BTC no tiene datos imputados.
- **Electricidad:** se ajusta el cambio de hora y se imputa el apagón del 25 y 26 de febrero de 2025.

---

## Modelos

| Modelo | Idea | Clase |
|---|---|---|
| FAR | regresión de la curva de mañana sobre las curvas anteriores | `FARBosq` |
| FAR, otras estimaciones | factores predictivos; correlación canónica | `FactoresPredictivos`, `FARCanonico` |
| SARIMA funcional | agrega diferencias, errores anteriores y efecto semanal | `SARIMAFuncional` |
| Persistencia | referencia: repite el día o la semana anterior | `Ingenuo` |

- Los FAR y el SARIMA aceptan **variables exógenas**, como el día de la semana o los feriados; el FAR
  con exógenas se llama FARX en el notebook.

---

## Evaluación

- **Sin mirar el futuro:** todo se estima y se elige con el entrenamiento. El pronóstico de $t+h$ usa
  sólo lo observado hasta $t$.
- **Pronóstico iterado:** a varios días, cada paso usa el pronóstico anterior.
- **Métricas** (`fit/metricas.py`): error (`rmse_f`, `mae_f`, `linf_medio`, `linf_max`) y bandas
  (cobertura `picp`, ancho `mpiw`, `winkler`, entre otras).
- **Diebold–Mariano** (`fit/pruebas.py`): dice si la diferencia entre dos modelos puede ser casualidad.
- Todos los modelos se comparan con los mismos días y la misma grilla.

---

## Notebooks

| Notebook | Contenido |
|---|---|
| `00_tratamiento_datos` | limpieza, imputación y exportación de las curvas |
| `01_analisis_datos` | correlaciones y rezagos, serie por serie |
| `02_modelos` | partición, selección de bases, modelos (persistencia, FAR, FARX, SARIMA) y comparación |

Los notebooks sólo llaman funciones; el cálculo vive en el paquete. El de modelos guarda sus
resultados en una carpeta con su nombre dentro de:

| Qué | Dónde |
|---|---|
| modelos ajustados y sus parámetros | `artefact/reales/` |
| curvas representadas en cada base | `data/functional/` |
| pronósticos | `data/predict/` |
| gráficos y tablas resumen | `reports/` |

---

## Estructura

```
model_times_series_fd/
├── datos/       descarga y lectura de los datos crudos
├── analisis/    limpieza, imputación, curvas, correlaciones y variables de calendario
├── bases/       bsplines, fourier, splinets, wavelets, tramos
├── models/      far, sarima_funcional, persistencia
├── fit/         métricas, bandas y pruebas
├── pipelines/   evaluación y comparación de modelos
├── graphics/    figuras
└── utils/       integración numérica (Dominio)
```

Además: `R/bases/` (bases en R, para validar las de Python), `references/` (bibliografía) y
`tests/`. El informe de esa comparación está en el commit `4f2c3f10` (`reports/00_bases/`).

---

## Pendientes

- Elegir la base por defecto y fijar la partición (80/20 es provisional).
- Decidir si los modelos se reajustan durante la prueba: la demanda eléctrica cambió de forma desde
  2024 y un solo ajuste queda viejo.
- Decidir cómo tratar la falta de estacionariedad de las tres series.

---

## Referencias

- Bosq, D. (2000). *Linear Processes in Function Spaces*. Springer. doi:10.1007/978-1-4612-1154-9
- Kargin, V. y Onatski, A. (2008). Curve forecasting by functional autoregression. *JMVA*, 99(10),
  2508–2526. doi:10.1016/j.jmva.2008.03.001
- Leurgans, S. E., Moyeed, R. A. y Silverman, B. W. (1993). Canonical correlation analysis when the
  data are curves. *JRSS-B*, 55(3), 725–740. doi:10.1111/j.2517-6161.1993.tb01936.x
- Mestre, G., Portela, J., Muñoz San Roque, A. y Alonso, E. (2020). Forecasting hourly supply curves in
  the Italian Day-Ahead electricity market with a double-seasonal SARMAHX model. *IJEPES*, 121, 106083.
  doi:10.1016/j.ijepes.2020.106083
- Zamani, A., Haghbin, H., Hashemi, M. y Hyndman, R. J. (2022). Seasonal functional autoregressive
  models. *JTSA*, 43(2), 197–218. doi:10.1111/jtsa.12608
- Aue, A., Horváth, L. y Pellatt, D. F. (2017). Functional generalized autoregressive conditional
  heteroskedasticity. *JTSA*, 38(1), 3–21. doi:10.1111/jtsa.12192
- Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *JBES*, 13(3), 253–263.
  doi:10.1080/07350015.1995.10524599
- Harvey, D., Leybourne, S. y Newbold, P. (1997). Testing the equality of prediction mean squared
  errors. *IJF*, 13(2), 281–291. doi:10.1016/S0169-2070(96)00719-4
