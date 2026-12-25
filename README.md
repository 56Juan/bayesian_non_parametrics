# bayesian_non_parametrics
This repository contains the development of my thesis on Bayesian nonparametric models applied to functional time series. It includes theoretical foundations, computational implementations, and Bayesian inference methods. The repository is designed as a modular and extensible platform for future research and model extensions.

---

## Qué contiene esta rama

La rama `model_times_series_fd` estudia, implementa y compara **modelos clásicos de series de tiempo
funcionales**. Cada observación es una curva $X_t(\tau)$, $\tau\in[0,1]$ (un día de datos en una
grilla de $G$ puntos), y la tarea es pronosticar la curva siguiente con una evaluación que nunca mira
el futuro. Los datos se usan sólo como curvas, sin lectura financiera.

**Estado (2026-12-09).**

| Etapa | Qué | Estado |
|---|---|---|
| 1. Datos | descarga, lectura cruda, descriptivo, limpieza, imputación y exportación de tres series ([datos](#datos)) | cerrada |
| 2. Bases | estudio de la representación de las curvas ([bases](#bases)) | siguiente |
| 3. Modelos | FAR (Bosq, Kargin–Onatski, CCA), gemelas escalares, FGARCH ([modelos](#modelos)) | implementados; después de las bases, primero el pipeline del más básico, y el FGARCH al final |

Contenido: [instalación](#instalación) · [convenciones](#convenciones) ·
[mapa del paquete](#mapa-del-paquete) · [datos](#datos) · [bases](#bases) · [modelos](#modelos) ·
[evaluación](#evaluación) · [notebooks y reportes](#notebooks-y-reportes) ·
[pendientes](#pendientes) · [referencias](#referencias)

---

## Instalación

```bash
pip install -e .                      # numpy, scipy, pandas, matplotlib
pip install -e ".[notebooks,tests]"   # opcional: ipykernel, nbformat, nbclient, pytest
python -m pytest tests -q
```

Requiere Python 3.12 o superior, porque numpy 2.5 y scipy 1.18 lo exigen (probado con 3.14;
versiones en `requirements.txt`). `nbclient` trae `jupyter execute`, para correr un notebook sin
abrirlo; en Windows, con `PYTHONUTF8=1` para no dañar las tildes. Cada rama de la tesis vive en su
propia carpeta: si un notebook importa código viejo, el `pip install -e .` apunta a otra carpeta y
hay que reinstalar desde la raíz de esta.

---

## Convenciones

- **Curvas como filas.** Una serie de curvas es una matriz `(T, G)`: la fila $t$ es la curva $X_t$
  evaluada en la grilla `tau` de $G$ puntos.
- **Una sola cuadratura.** Toda integral en $\tau$ usa los pesos trapezoidales normalizados a masa uno
  de `utils.quadrature.pesos_normalizados`: $\langle f,g\rangle=\sum_g w_g\,f(\tau_g)\,g(\tau_g)$ con
  $\sum_g w_g=1$, de modo que una integral es un promedio sobre el dominio. `pesos_tau` (uno no
  negativo por punto) pondera tramos de $\tau$, y `Dominio(tau, pesos_tau)` junta grilla y
  ponderación en un objeto que se pasa igual a modelos y métricas.
- **Sin look-ahead.** La media, la FPCA, los operadores, el número de componentes, $M$ y los
  cuantiles de las bandas salen sólo del entrenamiento. El pronóstico de $t+h$ usa información
  hasta $t$.
- **Interfaz.** Lo que recibe cada constructor depende del modelo, pero todos reciben los datos en
  `ajustar(X)`, que devuelve el modelo ajustado, y pronostican con `predecir(X, h)`, iterado, una fila
  por origen; `intervalos(...)` devuelve `(pred, li, ls)`. En el FAR es el contrato `ModeloFAR`
  ([modelos](#modelos)). Lo estimado termina en `_` (`mu_`, `d_`,
  `seleccion_`, ...).
- Código, docstrings y nombres en español.

---

## Mapa del paquete

```
model_times_series_fd/
├── datos/                 sólo descarga (auxiliar) y lectura cruda (uso): binance, quotsoft, coordinador
├── analisis/              descriptivo, seleccion, transformaciones, grilla, imputacion, conjuntos
├── bases/                 BaseBSpline, BaseFourier, BaseFPCA, Suavizador, elegir_K   (splinets, wavelets: vacías)
├── models/
│   ├── far/               un subpaquete por método; cada uno importa sólo de comun
│   │   ├── comun/         ModeloFAR (contrato), Seleccion, validar_por_prediccion, FARGrilla
│   │   ├── far_bosq/      FARBosq, ajustar_bosq, componentes_por_varianza
│   │   ├── far_ko/        FactoresPredictivos, seleccionar_factores
│   │   └── far_cca/       FARCanonico, seleccionar_canonico, penalizacion_curvatura
│   ├── sarima_funcional/  SARIMAFuncional, seleccionar_sarima
│   ├── gemelas/           Media, Ingenuo, T1Nivel, T2UltimoValor, T3PorPunto, seleccionar_gemelas
│   └── garch_funcional/   FGARCH11, VarianzaConstante, EWMAFuncional, qlike_f, ljung_box
├── fit/                   metricas (las 10 métricas, evaluar, evaluar_ventanas), pruebas (diebold_mariano, ljung_box)
├── pipelines/             etapas (notebooks por método), pronostico (alinear, pronostico_modelo)
├── graphics/              descriptivo (notebook 00), etapas, bosq, ko, cca (notebooks por método)
└── utils/quadrature.py    pesos_trapezoidales, pesos_normalizados, Dominio, como_dominio
```

---

## Datos

`datos/` sólo descarga y lee: cada lector devuelve un `DataFrame` fecha × columnas con el calendario
completo y NA donde falta, sin rellenar ni transformar. Todo lo demás (selección, cambio de hora,
imputación, curvas) está en `analisis/` y lo orquesta el notebook `00_tratamiento_datos`. Los datos
crudos no se versionan (`data/raw/*/` está en `.gitignore`) y quedan fijos: no se descargan más.

| Serie | Descarga (`datos.auxiliar`) | Lectura (`datos`) | Crudo en `data/raw/` |
|---|---|---|---|
| `btc` | `descargar_velas`: velas BTCUSDT de 5 min de Binance | `leer_velas()`: índice UTC, todas las columnas | `cripto_binance/BTCUSDT_5m_20200101_20260831.csv` |
| `beijing` | `descargar_beijing_quotsoft`: archivos diarios de quotsoft.net (desde 2013-12-06) | `leer_beijing_quotsoft(variable="PM2.5")`: hora × estación; las estaciones renombradas en 2021 conservan su nombre anterior | `beijing_quotsoft/beijing_all_AAAAMMDD.csv` |
| `electricidad` | `descargar_demanda_chile`: demanda real horaria del Sistema Eléctrico Nacional (API SIP del Coordinador; la clave `KEY` va en `.env`, fuera de git), un CSV por mes | `leer_demanda_chile()`: hora local de Chile con zona horaria; los días de cambio de hora tienen 23 o 25 filas | `cen_demanda_real/demanda_real_AAAAMM.csv` |

### Tratamiento (notebook `00_tratamiento_datos`)

1. **Descriptivo** de la serie cruda (`analisis.descriptivo`, genérico para cualquier fecha ×
   columnas): `resumen_faltantes`, `huecos`, `faltantes_por_periodo`, `resumen_por_dia`,
   `dias_menos_observaciones`, `distribucion` y `resumen_atipicos` (IQR o MAD); figuras en
   `graphics.descriptivo` (`serie_cruda`, `histogramas`).
2. **Selección** (`seleccionar`): rango de días completos y columnas.
3. **Hora de reloj** (`a_reloj_local`): lleva un índice con zona horaria a la hora del reloj local,
   con todos los días del mismo largo. La hora repetida del día de 25 h se promedia; la que no
   existe en el día de 23 h queda NA y se imputa.
4. **Transformación**: BTC en log (`logaritmo`).
5. **Datos a NA**: tramos que se descartan antes de imputar (el apagón nacional de Chile, del
   2025-02-25 15:00 al 2025-02-26 12:00).
6. **Imputación**, según la fracción de NA de cada día, con umbral $u=0.75$:
   - Días con más de $u$ de NA, `imputar_vecinos(df, u, paso, log)`: con $\bar x$ la media de los
     días completos más cercanos antes y después (saltando de a `paso` días) y $O$ las horas
     observadas del día,

$$
\hat x_g=\bar x_g+c,\qquad c=\frac1{\lvert O\rvert}\sum_{g\in O}(x_g-\bar x_g)\quad(c=0\ \text{si}\ O=\varnothing).
$$

   - El resto, `imputar_pchip(df, u, log)`: la interpolación cúbica monótona por tramos de
     Fritsch–Carlson sobre la serie continua, que no crea máximos ni mínimos dentro de un hueco. Un
     tramo de NA se imputa sólo si todos los días que toca tienen a lo más $u$ de NA, y nunca se
     extrapola.
   - Beijing: `paso=1`, en log. Electricidad: `paso=7` (el mismo día de la semana).
7. **Curvas** (`a_curvas`): matriz día × $G$ con columnas `HH:MM`, y la máscara de puntos imputados.
8. **Exportación** a `data/processed/`: `curvas_<serie>.csv` e `imputados_<serie>.csv`
   (1 = punto imputado).

| Serie | Curva | Rango | Días × $G$ | Imputados |
|---|---|---|---|---|
| `btc` | log del `volume` de 5 min, día UTC | 2023-04-01 a 2026-08-31 | 1249 × 288 | 0 |
| `beijing` | PM2.5 horario de la estación Wanliu (`wanliu`) | 2018-01-01 a 2026-12-07 | 3263 × 24 | 2249 puntos en 812 días |
| `electricidad` | demanda real del SEN en MWh, hora de reloj de Chile | 2018-01-01 a 2026-05-12 | 3054 × 24 | 30 puntos (22 del apagón, 8 del cambio de hora) |

### Lectura de las curvas

`analisis.cargar_conjunto(nombre, corte=None)` lee las curvas exportadas y devuelve un `Conjunto`:
`X` $(T, G)$, los días `unidades`, la grilla `tau` ($\tau_g=g/G$; el valor $g$ es el de la hora o
vela $g-1$ del día), `incompleto` (días con algún punto imputado), `corte`, `G` e `i_ini` (días de
entrenamiento). `corte` es la fecha del primer día de prueba o la fracción de días de entrenamiento;
por defecto 0.8, provisional. `revisar()` resume huecos de calendario, duplicados, valores no finitos
y días incompletos.

```python
from model_times_series_fd.analisis import cargar_conjunto

c = cargar_conjunto("btc")                    # (1249, 288)
X, unidades, tau, n_ent = c.X, c.unidades, c.tau, c.i_ini
X_ent = X[:n_ent]
c.revisar()
```

---

## Bases

Siguiente etapa: estudiar cómo representar las curvas, con la interpretabilidad local como criterio
central (que un coeficiente hable de un tramo de $\tau$). El estudio irá en un notebook directamente en
`notebooks/`. Lo que existe hoy:

- `Suavizador(tau, Phi, pesos_tau)`: ajusta cada curva por separado por mínimos cuadrados en la
  métrica $L^2(w)$, $c=\arg\min\lVert x-\Phi c\rVert_w^2$; `coeficientes`, `evaluar`, `suavizar`,
  `gcv` y `error_l2`.
- `BaseBSpline(tau, K, grado=3)`: nudos interiores equiespaciados, Gram banda.
- `BaseFourier(tau, K)`: $K$ impar; el período es el largo de la grilla más un paso, y una curva que
  no vuelve a su valor inicial deja error de borde.
- `BaseFPCA(tau, K).ajustar(X_ent)`: las $K$ primeras autofunciones de la covarianza de
  entrenamiento; comprime al máximo, pero sus funciones son globales y dependen de los datos. Sin GCV
  ($K$ por varianza explicada).
- `elegir_K(X_ent, fabrica, candidatos)`: $K$ por GCV promedio,
  $\lVert x-Hx\rVert_w^2/(1-K/G)^2$, sobre las curvas de entrenamiento. Como cada día se suaviza sólo
  con sus propios puntos, no hay look-ahead entre días; lo único que se elige con datos es $K$.
- `splinets/` y `wavelets/`: vacías.

```python
from model_times_series_fd.bases.bsplines import BaseBSpline
from model_times_series_fd.bases.suavizado import elegir_K

K, gcv = elegir_K(X_ent, lambda K: BaseBSpline(tau, K), range(4, 145))
X_suave = BaseBSpline(tau, K).suavizar(X)
```

---

## Modelos

Implementados y probados, pero se revisan cuando termine el estudio de bases; su documentación
detallada se reescribe en esa etapa.

| Familia | Modelo | Clase | Referencia |
|---|---|---|---|
| Media | FAR con FPCA truncada; rezagos `[1]` por Yule–Walker, más rezagos por MCO sobre los scores | `FARBosq` | Bosq (2000) |
| Media | FAR con factores predictivos | `FactoresPredictivos` | Kargin y Onatski (2008) |
| Media | FAR por correlación canónica funcional | `FARCanonico` | Leurgans, Moyeed y Silverman (1993) |
| Referencias de media | media, persistencia, semanal y gemelas escalares (nivel, último valor, AR por punto) | `Media`, `Ingenuo`, `T1Nivel`, `T2UltimoValor`, `T3PorPunto` | — |
| Varianza | FGARCH(1,1) funcional, con exógena opcional | `FGARCH11` | Aue, Horváth y Pellatt (2017) |
| Referencias de varianza | homocedástica, EWMA | `VarianzaConstante`, `EWMAFuncional` | — |

Los tres FAR cumplen el contrato `models.far.comun.ModeloFAR`: el constructor depende del método,
pero todos reciben los datos en `ajustar(X)` y pronostican con `predecir(X, h)` (iterado: cada paso usa el
pronóstico anterior); el contrato arma `residuos` e `intervalos`. Comparten la forma
$\hat\Psi=\sum_{j\le k}a_j\otimes b_j$ (pesos $b_j$, cargas $a_j$) y los mismos atributos (`mu_`,
`d_`, `rezagos_`, `importancia_`, `pesos_`, `cargas_`, `seleccion_`, ...). Cada método vive en su
propio subpaquete y no importa los otros (`test_far_contrato.py`).

---

## Evaluación

### Métricas

`fit/metricas.py` define las 10 métricas sobre arreglos `(n, G)`, con $n$ orígenes; las integrales
usan los pesos normalizados, y $a=1-$`nivel`.

| Bloque | Métrica | Definición |
|---|---|---|
| A, error | `mae_f` | $\frac1n\sum_i\int\lvert\hat X_i-X_i\rvert\,d\tau$ |
| A, error | `rmse_f` | $\big(\frac1n\sum_i\int(\hat X_i-X_i)^2\,d\tau\big)^{1/2}$ |
| A, error | `linf_medio` | promedio sobre orígenes de $\max_\tau\lvert\hat X_i-X_i\rvert$ |
| A, error | `linf_max` | el peor error de todos los orígenes |
| B, bandas | `mpiw` | ancho medio, $\frac1n\sum_i\int(U_i-L_i)\,d\tau$ |
| B, bandas | `picp` | cobertura por punto $(i,\tau)$ |
| B, bandas | `picp_simultaneo` | fracción de curvas enteras dentro de la banda |
| B, bandas | `winkler` | $W=(U-L)+\frac2a(L-X)_++\frac2a(X-U)_+$, integrado y promediado |
| B, bandas | `winkler_max_medio` | el peor punto de $W$ de cada curva, promediado |
| B, bandas | `winkler_max_glob` | el peor punto de $W$ de todos los orígenes |

`evaluar(X_obs, X_pred, tau, li, ls, nivel)` devuelve las 10 (el bloque B sólo si hay bandas) y
`evaluar_ventanas(..., w, paso)` las calcula en ventanas móviles de `w` orígenes.

```python
from model_times_series_fd.fit.metricas import evaluar, evaluar_ventanas

# pred, li, ls: pronóstico y banda de los días de prueba, (n, G) cada uno
evaluar(X[n_ent:], pred, tau, li, ls, nivel=0.95)
evaluar_ventanas(X[n_ent:], pred, tau, w=30, li=li, ls=ls, nivel=0.95)
```

### Protocolo

- **Look-ahead**: la FPCA, la media, los operadores y los hiperparámetros salen sólo del
  entrenamiento; el pronóstico de $t+1$ usa información hasta $t$.
- **Pronóstico iterado**: a $h>1$ se pronostica $t+1$ y cada paso siguiente con el pronóstico
  anterior; no hay modo directo.
- **Truncamiento**: el número de componentes y $M$ se deciden sólo con el entrenamiento.
- **Misma partición y misma grilla** para todos los modelos, y contra las referencias simples (media
  de entrenamiento, curva cero, persistencia) y la gemela escalar cuando existe.

### SARIMA funcional y variables exógenas

`SARIMAFuncional(dominio, orden=(1, 0, 1), estacional=(0, 1, 1, 7))` es un SARIMA multiplicativo con
operadores sobre los scores de la FPCA, con el mismo contrato que los FAR. Los FAR y el SARIMA
aceptan variables exógenas escalares; al predecir se pasan los días de `X` y los `h` siguientes:

```python
Z = exogenas_calendario(c.unidades, ("dia",))                    # categorías 0/1
FARBosq(dom, 1).ajustar(X[:n])                                   # FAR clásico
FARBosq(dom, [1, 7]).ajustar(X[:n])                              # rezagos específicos
FARBosq(dom, [1, 7]).ajustar(X[:n], exogenas=Z[:n])              # con el día de la semana
SARIMAFuncional(dom, (1, 0, 1), (0, 1, 1, 7)).ajustar(X[:n])     # SARIMA funcional
```

### Gemelas escalares

`models/gemelas` tiene modelos sin estructura funcional con el mismo contrato `ModeloFAR`, así que
comparten con el FAR la alineación de los pronósticos y las bandas (cuantiles de los residuos de
entrenamiento).

| Clase | Pronóstico de $X_{t+h}$ |
|---|---|
| `Media` | la curva media de entrenamiento |
| `Ingenuo(estacion=1)` / `Ingenuo(estacion=7)` | persistencia $X_t$ / semanal $X_{t+h-7\lceil h/7\rceil}$ |
| `T1Nivel` | AR sobre el nivel $y_t=\int X_t$, con la forma de la media: $\hat\mu+(\hat y_{t+h}-\bar y)$, iterado |
| `T2UltimoValor` | MCO por $\tau$ sobre el último valor del día $X_t(\tau_G)$ y sus rezagos, iterado: el último valor de la curva pronosticada alimenta el paso siguiente |
| `T3PorPunto` | un AR escalar independiente por $\tau$, iterado |

`seleccionar_gemelas(X_ent, tau)` ajusta las seis (media, persistencia, semanal, T1, T2, T3) y elige
los rezagos de T1–T3 por validación hacia adelante dentro de `X_ent`, entre los candidatos de
`gemelas.CANDIDATOS`.

### Pruebas

`fit/pruebas.py` tiene `diebold_mariano(perdida_a, perdida_b, h)`: la prueba de Diebold y Mariano
(1995) sobre $d_t=L^a_t-L^b_t$, con la corrección de Harvey, Leybourne y Newbold (1997) (varianza de
largo plazo con $h-1$ rezagos y núcleo uniforme, estadístico escalado y $t$ con $n-1$ grados de
libertad). Un estadístico negativo favorece a `a`. También tiene `ljung_box(x, rezagos)`.
`etapas.pruebas_dm` aplica la primera a las pérdidas $\lVert e_t\rVert^2$ de cada modelo contra cada
rival, y `etapas.ljung_box_residuos` aplica la segunda al nivel $\int e_t$ y a la norma de los residuos.
`etapas.resumen_principal` junta, por horizonte, el error del modelo principal, la mejor gemela
en la prueba (un rival conservador, porque se elige mirando la prueba) y Diebold–Mariano contra ella.

### Etapas

`pipelines/etapas.py` arma las etapas de los notebooks por método: `construir_base`,
`comparar_bases`, `representar`, `estacionalidad_semanal`, `evaluar_modelos`, `unir_evaluaciones`,
`resumen_por_horizonte`, `pruebas_dm`, `resumen_principal`, `ljung_box_residuos` y
`guardar_configuracion`; `pipelines/pronostico.py` alinea los pronósticos por día objetivo
(`alinear`, `pronostico_modelo`).

---

## Notebooks y reportes

| Notebook | Contenido |
|---|---|
| `notebooks/00_tratamiento_datos.ipynb` | lectura, descriptivo, selección, imputación y exportación de las curvas a `data/processed/` |
| `notebooks/FAR_por_metodo/01_FAR_Bosq.ipynb` | Bosq, rezagos {1} y {1, 7}, en los tres conjuntos |
| `notebooks/FAR_por_metodo/02_FAR_KO.ipynb` | factores predictivos de Kargin y Onatski, rezagos {1} y {1, 7}, en los tres conjuntos |
| `notebooks/FAR_por_metodo/03_FAR_CCA.ipynb` | CCA funcional, rezagos {1} y {1, 7}, en los tres conjuntos |

Los notebooks 01–03 comparten estructura: **0** imports; **1** parámetros en una sola celda,
guardados en `artefact/reales/<NN>_<nombre>/config.json`; **2** datos y partición
(`cargar_conjunto`); **3** base y representación, sólo con el entrenamiento; **4** entrenamiento
(hiperparámetros por validación hacia adelante, con y sin la media del día de la semana, gemelas y
diagnóstico); **5** evaluación en la prueba contra referencias y gemelas. Sus figuras salen de
`graphics.etapas` y de `graphics.bosq`, `graphics.ko` y `graphics.cca`. Se volverán a correr sobre
los datos nuevos en la etapa de modelos.

Los notebooks sólo orquestan; el cálculo vive en el paquete. Los resultados van a
`reports/<NN>_<nombre>/`, una carpeta plana por notebook con su mismo nombre.

---

## Pendientes

- **Bases**: el estudio de representación (splinets, wavelets y la comparación con B-splines,
  Fourier y FPCA).
- **Partición**: el corte de 0.8 es provisional.
- **BTC**: falta registrar por qué la serie parte el 2023-04-01 (el crudo empieza el 2020-01-01).
- **Modelos**: primero el pipeline del modelo más básico; después revisar y correr los FAR sobre los datos nuevos (incluida la escala, cruda o log, de
  Beijing y electricidad); faltan FPCA con modelos por score (Hyndman–Ullah), FPCA dinámica,
  predicción no paramétrica, pruebas de estacionariedad y cambio estructural, y cointegración
  funcional. El FGARCH queda pendiente hasta tener ese pipeline.

---

## Referencias

- Aue, A., Horváth, L. y Pellatt, D. F. (2017). Functional generalized autoregressive conditional
  heteroskedasticity. *Journal of Time Series Analysis*, 38(1), 3–21. doi:10.1111/jtsa.12192
- Aue, A., Norinho, D. D. y Hörmann, S. (2015). On the prediction of stationary functional time
  series. *Journal of the American Statistical Association*, 110(509), 378–392.
  doi:10.1080/01621459.2014.909317
- Bosq, D. (2000). *Linear Processes in Function Spaces: Theory and Applications*. Lecture Notes in
  Statistics 149. Springer. doi:10.1007/978-1-4612-1154-9
- Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business &
  Economic Statistics*, 13(3), 253–263. doi:10.1080/07350015.1995.10524599
- Harvey, D., Leybourne, S. y Newbold, P. (1997). Testing the equality of prediction mean squared
  errors. *International Journal of Forecasting*, 13(2), 281–291. doi:10.1016/S0169-2070(96)00719-4
- Kargin, V. y Onatski, A. (2008). Curve forecasting by functional autoregression. *Journal of
  Multivariate Analysis*, 99(10), 2508–2526. doi:10.1016/j.jmva.2008.03.001
- Leurgans, S. E., Moyeed, R. A. y Silverman, B. W. (1993). Canonical correlation analysis when the
  data are curves. *Journal of the Royal Statistical Society, Series B*, 55(3), 725–740.
  doi:10.1111/j.2517-6161.1993.tb01936.x
