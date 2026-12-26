# Modelos Clásicos de Series de Tiempo Funcionales

Este repositorio implementa y compara **modelos clásicos de series de tiempo funcionales**: cada día de datos es una curva `X_t(τ)`, con `τ ∈ [0, 1]`, y la tarea es **pronosticar las curvas de los días siguientes**. El modelo de partida es el **autorregresivo funcional (FAR)** de [Bosq, 2000](references/ref_1.bib).

## Modelos
Se comparan cuatro tipos de modelo. Todos trabajan sobre la curva representada en una base y comparten la **misma partición, los mismos datos y las mismas métricas**.

**Representación de la curva:**  
`X_t(τ) ≈ Σ_k c_{t,k} φ_k(τ)`, con `k = 1, ..., K`

**Bases utilizadas:**
- **Splinets**: B-splines ortonormalizados, cada función mira un tramo del día
- **Fourier**: senos y cosenos, cada función mira todo el día
- **Wavelets**: detalle local por escala
- **Tramos**: media de la curva en cada bloque de horas

**FAR:**  
`X_t − μ = Σ_i Ψ_i (X_{t−i} − μ) + ε_t`, con 1 rezago o con los rezagos 1 a 7

**Operador:**  
`(Ψ_i x)(τ) = ∫ ψ_i(τ, s) x(s) ds`

**Estimadores del operador:**
- **Clásico**: componentes principales funcionales, las direcciones de mayor varianza ([Bosq, 2000](references/ref_1.bib))
- **KO**: factores predictivos, las direcciones que más reducen el error de pronóstico ([Kargin y Onatski, 2008](references/ref_1.bib))
- **CCA**: correlación canónica, las direcciones de hoy más correlacionadas con las de mañana ([Leurgans et al., 1993](references/ref_1.bib))

**FARX (FAR con variables exógenas):**  
`X_t = μ + Σ_k β_k(τ) (z_{t,k} − z̄_k) + U_t`, con `U_t` un FAR y `z_t` el día de la semana

**SARIMA funcional:**  
`Φ(B) Φ_s(B^s) (1 − B)^d (1 − B^s)^D (X_t − μ) = Θ(B) Θ_s(B^s) ε_t`, con operadores como coeficientes ([Mestre et al., 2020](references/ref_1.bib); [Zamani et al., 2022](references/ref_1.bib))

**Persistencia (referencia):**  
`X̂_{t+1} = X_t`

## Evaluación

- **Partición**: 80 % entrenamiento y 20 % prueba (provisional). Las bases, los componentes y los órdenes se eligen sólo con el entrenamiento.
- **Pronóstico**: iterado; a varios días, cada paso usa el pronóstico anterior.
- **Reajuste**: durante la prueba los modelos se vuelven a estimar cada 30 días, sin elegir de nuevo los hiperparámetros.
- **Métricas**: 4 de error y 6 de intervalos de predicción, más la prueba de Diebold–Mariano para comparar modelos.

## Estructura del Repositorio
```
model_times_series_fd/
├── model_times_series_fd/
│   ├── datos/                 # Descarga y lectura de los datos crudos
│   ├── analisis/              # Limpieza, imputación, correlaciones y calendario
│   ├── bases/                 # B-splines, Fourier, splinets, wavelets y tramos
│   ├── models/
│   │   ├── far/               # FAR clásico, KO y CCA
│   │   ├── sarima_funcional/  # SARIMA funcional
│   │   └── persistencia/      # Modelo de referencia
│   ├── fit/                   # Métricas, bandas y pruebas
│   ├── pipelines/             # Evaluación y comparación de modelos
│   ├── graphics/              # Módulos de gráficas
│   ├── utils/                 # Integración numérica y cálculo en paralelo
│   └── __init__.py
│
├── artefact/
│   └── reales/                # Modelos ajustados (.pkl, fuera de git) y sus parámetros (.json)
│
├── data/
│   ├── raw/                   # Datos crudos (fuera de git)
│   ├── processed/             # Curvas limpias e indicador de puntos imputados
│   ├── functional/            # Curvas representadas en cada base
│   └── predict/               # Pronósticos de la prueba
│
├── notebooks/
│   ├── 00_tratamiento_datos.ipynb   # Limpieza e imputación
│   ├── 01_analisis_datos.ipynb      # Correlaciones y rezagos
│   └── 02_modelos.ipynb             # Bases, modelos y comparación
│
├── reports/                   # Gráficos y tablas, una carpeta por notebook
├── references/                # Bibliografía (.bib)
├── R/bases/                   # Las mismas bases en R
├── tests/                     # Pruebas del paquete; datos_r/ guarda las referencias de R
│
├── pyproject.toml             # Configuración del proyecto
├── requirements.txt           # Versiones de las dependencias
├── README.md                  # Documento principal
└── __init__.py                # Marca el repositorio como unidad lógica
```

## Instalación

Requiere Python 3.12 o superior.

```bash
pip install -e ".[notebooks,tests]"
python -m pytest tests -q
```

## Aplicación

La aplicación real usa tres series, ya limpias en `data/processed/`:

| Serie | Curva de cada día | Rango | Días × puntos | Fuente |
|---|---|---|---|---|
| `electricidad` | demanda horaria de Chile, en MWh | 2018-01-01 a 2026-05-12 | 3.054 × 24 | [Coordinador Eléctrico Nacional](https://www.coordinador.cl) |
| `btc` | log del volumen de BTCUSDT cada 5 min | 2023-04-01 a 2026-08-31 | 1.249 × 288 | [Binance](https://www.binance.com) |
| `beijing` | PM2.5 horario de la estación Wanliu | 2018-01-01 a 2026-12-07 | 3.263 × 24 | [quotsoft.net](https://quotsoft.net/air/) |

**Escala:** Beijing se modela en logaritmo y electricidad en su escala original. BTC ya viene en logaritmo.

**Datos crudos:** no están en git. Sólo hacen falta para rehacer `00_tratamiento_datos`, y se descargan con las funciones de `datos/auxiliar/`. La de electricidad necesita una clave de la API del Coordinador, guardada como `KEY` en un archivo `.env` en la raíz. Los notebooks `01_analisis_datos` y `02_modelos` parten de `data/processed/`.

## Extra

La descarga, limpieza e imputación de los datos están en `datos/`, `analisis/` y el notebook `00_tratamiento_datos`.