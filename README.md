# bayesian_non_parametrics
This repository contains the development of my thesis on Bayesian nonparametric models applied to functional time series. It includes theoretical foundations, computational implementations, and Bayesian inference methods. The repository is designed as a modular and extensible platform for future research and model extensions.

---

## Qué contiene esta rama

La rama `model_times_series_fd` estudia, implementa y compara **modelos clásicos de series de tiempo
funcionales**. Cada observación es una curva $X_t(\tau)$, $\tau\in[0,1]$ (por ejemplo, un día de
precios cada 5 minutos), y la tarea es pronosticar la curva siguiente, con una evaluación que nunca
mira el futuro.

| Familia | Modelo | Clase | Referencia |
|---|---|---|---|
| Media | FAR(1) con el estimador de Bosq | `FAR1Bosq` | Bosq (2000) |
| Media | FAR(p) con rezagos arbitrarios (VAR sobre los scores de la FPCA) | `FARp` | Bosq (2000); Aue, Norinho y Hörmann (2015) |
| Media | FAR con factores predictivos | `FactoresPredictivos` | Kargin y Onatski (2008) |
| Media | FAR por correlación canónica funcional | `FARCanonico` | Leurgans, Moyeed y Silverman (1993) |
| Varianza | FGARCH(1,1) funcional, con exógena opcional | `FGARCH11` | Aue, Horváth y Pellatt (2017) |
| Varianza | Referencias: homocedástica, EWMA y gemela escalar | `VarianzaConstante`, `EWMAFuncional`, `FGARCH11.forma_escalar` | — |
| Referencias de media | Media, persistencia, semanal y gemelas escalares (nivel, último valor, AR por punto) | `Media`, `Ingenuo`, `T1Nivel`, `T2UltimoValor`, `T3PorPunto` | — |

Los modelos de media y de varianza se encadenan en un pipeline FAR + FGARCH, y todo se evalúa con las
mismas 10 métricas funcionales sobre la misma partición. Hay tres conjuntos de curvas diarias, usados
sólo como datos de curvas: las velas de 5 minutos de BTCUSDT (Binance), el PM2.5 horario de Beijing y
la carga eléctrica de Portugal ([datos y curvas](#datos-y-curvas)).

Contenido: [instalación](#instalación) · [convenciones](#convenciones) ·
[mapa del paquete](#mapa-del-paquete) · [modelos para la media](#modelos-para-la-media) ·
[modelos para la varianza](#modelos-para-la-varianza) ·
[media y varianza juntas](#media-y-varianza-juntas) · [evaluación](#evaluación) ·
[datos y curvas](#datos-y-curvas) · [gráficos, notebooks y reportes](#gráficos-notebooks-y-reportes) ·
[cómo se verificó](#cómo-se-verificó) · [resultados con BTC](#resultados-de-referencia-con-btc) ·
[limitaciones y pendientes](#limitaciones-y-pendientes) · [referencias](#referencias)

---

## Instalación

```bash
pip install -e .                      # numpy, scipy, pandas, matplotlib
pip install -e ".[notebooks,tests]"   # opcional: ipykernel, nbformat, nbclient, pytest
python -m pytest tests -q
```

Requiere Python 3.12 o superior, porque numpy 2.5 y scipy 1.18 lo exigen (probado con 3.14;
versiones en `requirements.txt`). `nbclient` trae `jupyter execute`, para correr un notebook sin
abrirlo; en Windows, con `PYTHONUTF8=1` para no dañar las tildes. Cada rama de la
tesis vive en su propia carpeta: si un notebook importa código viejo, el `pip install -e .` apunta a
otra carpeta y hay que reinstalar desde la raíz de esta.

Los datos no se versionan (`data/raw/*/` está en `.gitignore`). `datos.RUTA_BTC` espera
`data/raw/cripto_binance/BTCUSDT_5m_20200101_20260831.csv`; `RUTA_BEIJING`, los 12 archivos
`PRSA_Data_*.csv` de `data/raw/beijing_prsa/` (UCI 501); y `RUTA_ELECTRICIDAD`,
`data/raw/uci_electricity/LD2011_2014.txt` (UCI 321). La primera lectura de electricidad guarda la serie
agregada en `data/processed/electricidad_activos_15min.npz` (1 MB).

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
  `ajustar(X)`, que devuelve el modelo ajustado, y pronostican con `predecir(X, h, modo)`, una fila
  por origen; `intervalos(...)` devuelve `(pred, li, ls)`. En el FAR es el contrato `ModeloFAR`
  ([un paquete por método](#un-paquete-por-método)). Lo estimado termina en `_` (`mu_`, `A_`,
  `seleccion_`, ...).
- Código, docstrings y nombres en español.

---

## Mapa del paquete

```
model_times_series_fd/
├── models/
│   ├── far/               un subpaquete por método; cada uno importa sólo de comun
│   │   ├── comun/         ModeloFAR (contrato), validar_por_prediccion, FARGrilla (base de KO y CCA)
│   │   ├── far_bosq/      FAR1Bosq, FARp, seleccionar_p, seleccionar_far_p, seleccion (modos de truncamiento)
│   │   ├── far_ko/        FactoresPredictivos, seleccionar_factores
│   │   └── far_cca/       FARCanonico, seleccionar_canonico, penalizacion_curvatura
│   ├── gemelas/           Media, Ingenuo, T1Nivel, T2UltimoValor, T3PorPunto, seleccionar_gemelas
│   └── garch_funcional/   FGARCH11, VarianzaConstante, EWMAFuncional, qlike_f, ljung_box
├── bases/                 BaseBSpline, BaseFourier, BaseFPCA, Suavizador, elegir_K   (splinets, wavelets: vacías)
├── fit/                   metricas (las 10 métricas, evaluar, evaluar_ventanas), pruebas (diebold_mariano, ljung_box)
├── utils/quadrature.py    pesos_trapezoidales, pesos_normalizados, Dominio, como_dominio
├── datos/                 binance, beijing, electricidad; conjuntos (cargar_conjunto, revisar_curvas, atipicos)
├── pipelines/             etapas (notebooks por método), corrida, rodante, experimento, pronostico, fgarch, far_fgarch
└── graphics/              etapas (notebooks por método), far (experimento rodante), fgarch (FAR + FGARCH)
```

Los ejemplos de abajo se pueden correr en orden; todos parten de este bloque:

```python
from model_times_series_fd.datos import leer_velas, curvas_por_unidad
from model_times_series_fd.pipelines.fgarch import n_entrenamiento

velas = leer_velas()                                                     # BTCUSDT 5 min, UTC
X, unidades, tau, incompleto = curvas_por_unidad(velas, "1D", "5min", "log_apertura")   # (días, 288)
n_ent = n_entrenamiento(unidades, "2025-01-01")                          # días antes del corte
X_ent = X[:n_ent]
```

---

## Modelos para la media

### Un paquete por método

Cada estimador del FAR vive en su propio subpaquete de `models/far/` y se usa solo: `far_bosq`,
`far_ko` y `far_cca` importan únicamente de `comun`, nunca entre ellos, así que importar uno no carga
los otros (lo comprueba `test_far_contrato.py`).

Lo que recibe cada constructor depende del método (`p` y `criterio` en Bosq, `k` y `alpha` en
Kargin–Onatski, `k` y `suavidad` en la CCA), pero todos cumplen el contrato `comun.ModeloFAR`:

| Pieza | Qué hace |
|---|---|
| constructor | recibe la grilla `tau` (o un `Dominio`), `pesos_tau` opcionales y los hiperparámetros del método |
| `ajustar(X)` | recibe los datos, `(T, G)` con una curva por fila, estima todo con ellos y devuelve el modelo |
| `predecir(X, h, modo)` | pronostica a `h` pasos desde cada origen con historia completa: `(n - m + 1, G)`, con `m` el rezago máximo; `modo` es `"iterado"` o `"directo"` |
| `residuos`, `intervalos` | los arma el contrato a partir de `predecir`, iguales para todos |
| `nucleo`, `radio_espectral`, `proporcion_explicada` | el diagnóstico de la [forma común](#forma-común-de-los-tres-estimadores), que define cada método |

Un modelo nuevo hereda de `ModeloFAR`, define esas piezas y ya sirve para `validar_por_prediccion`.

```python
from model_times_series_fd.models.far.far_bosq import FAR1Bosq        # sólo Bosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.far.far_cca import FARCanonico
from model_times_series_fd.models.far.comun import ModeloFAR, validar_por_prediccion
```

### FAR(1) de Bosq

**Modelo.**

$$
X_{t+1}-\mu=\Psi\,(X_t-\mu)+\varepsilon_{t+1},
$$

con $\Psi$ un operador lineal acotado de $L^2[0,1]$ y $\varepsilon_t$ ruido blanco funcional.

**Estimación** (Bosq, 2000, cap. 8), con las curvas de entrenamiento $X_1,\dots,X_T$:

1. Media y covarianza: $\hat\mu=\frac1T\sum_t X_t$ y
   $\hat C_0=\frac1T\sum_t(X_t-\hat\mu)\otimes(X_t-\hat\mu)$, con autovalores
   $\hat\lambda_1\ge\hat\lambda_2\ge\dots$ y autofunciones $\hat v_j$ ortonormales en $L^2$ (en el
   código, la SVD de $(X-\hat\mu)\sqrt w$).
2. Covarianza cruzada a un rezago:
   $\hat D\,x=\frac1{T-1}\sum_{t=1}^{T-1}\langle X_t-\hat\mu,x\rangle\,(X_{t+1}-\hat\mu)$.
3. Operador truncado a $k$ componentes:

$$
\hat\Psi=\pi^k\,\hat D\,\tilde C_0^{-1},\qquad
\tilde C_0^{-1}=\sum_{j=1}^{k}\hat\lambda_j^{-1}\,\hat v_j\otimes\hat v_j ,
$$

con $\pi^k$ la proyección sobre $\mathrm{span}\lbrace\hat v_1,\dots,\hat v_k\rbrace$. En los scores
$\xi_t=(\langle X_t-\hat\mu,\hat v_j\rangle)_{j\le k}$ es un VAR(1) de dimensión $k$:

$$
\xi_{t+1}\approx A\,\xi_t,\qquad
A=\hat\Gamma_1\,\mathrm{diag}(\hat\lambda_1,\dots,\hat\lambda_k)^{-1},\qquad
\hat\Gamma_1=\frac1{T-1}\sum_{t=1}^{T-1}\xi_{t+1}\,\xi_t^\top .
$$

`metodo="yw"` (por defecto) es esta forma de Yule–Walker, que es exactamente el estimador de Bosq.
`metodo="mco"` regresa $\xi_{t+1}$ sobre $\xi_t$ por mínimos cuadrados; difiere en muestras finitas
porque $\frac1{T-1}\sum_t\xi_t\xi_t^\top$ no es exactamente $\mathrm{diag}(\hat\lambda)$.

**Pronóstico.** Con `modo="iterado"`,
$\hat X_{t+h\mid t}=\hat\mu+\sum_{j\le k}\big[A^h\xi_t\big]_j\,\hat v_j$. Con `modo="directo"` se
estima un operador propio para cada horizonte, $A_h=\hat\Gamma_h\,\mathrm{diag}(\hat\lambda)^{-1}$.

**Bandas** (`intervalos`). Al pronóstico se le suman cuantiles de los residuos de entrenamiento a
horizonte $h$, $e_{t+h}=X_{t+h}-\hat X_{t+h\mid t}$:

- `tipo="puntual"`: cuantiles $a/2$ y $1-a/2$ en cada $\tau$, con $a=1-$`nivel` (cobertura por punto).
- `tipo="simultaneo"`: $m(\tau)\pm c\,s(\tau)$, con $m$ y $s$ la media y la desviación de los residuos
  y $c$ el cuantil `nivel` de $\max_\tau\lvert e(\tau)-m(\tau)\rvert/s(\tau)$ (cubre la curva entera).

Los residuos de entrenamiento son dentro de muestra y subestiman el error fuera de ella; el argumento
`residuos=` permite calibrar con otros.

**Diagnóstico.** `radio_espectral()` (de $A$; debe ser $\lt 1$), `varianza_explicada()`
($\sum_{j\le k}\hat\lambda_j/\operatorname{tr}\hat C_0$, igual a `proporcion_explicada()`),
`error_reconstruccion(X)`, `residuos(X, h)` y `seleccion_`, que guarda cómo se eligió $k$. `pesos_`,
`cargas_`, `criterio_` y `nucleo()` son los de la [forma común](#forma-común-de-los-tres-estimadores).

**La trampa.** $C_0^{-1}$ no es acotado: con $k$ grande entran autovalores chicos al denominador y el
ruido se amplifica. Por eso $k$ se elige con cuidado y sólo con el entrenamiento.

```python
from model_times_series_fd.models.far.far_bosq import FAR1Bosq

far = FAR1Bosq(tau, criterio="prediccion", max_componentes=8).ajustar(X_ent)
far.p, far.seleccion_["errores"]                 # k elegido y {k: RMSE_F de validación}
far.radio_espectral(), far.varianza_explicada()

pred = far.predecir(X[n_ent - 1:-1])             # fila t: pronóstico de X_{t+1}
pred, li, ls = far.intervalos(X[n_ent - 1:-1], nivel=0.95, tipo="simultaneo")
```

### Dos modos para elegir el número de componentes

El número de componentes $k$ (`p` en `FAR1Bosq`, `componentes` en `FARp`) sale de uno de tres
criterios (`criterio`), siempre con el entrenamiento:

| `criterio` | Regla | Parámetros (por defecto) |
|---|---|---|
| `"fijo"` | $k$ dado | `p` o `componentes` |
| `"varianza"` | el menor $k$ con $\sum_{j\le k}\hat\lambda_j/\sum_j\hat\lambda_j\ge$ `varianza` | `varianza` (0.95), `max_componentes` (sin tope) |
| `"prediccion"` | el $k$ que minimiza el RMSE_F del pronóstico en validación hacia adelante | `max_componentes` (10), `frac_val` (0.2), `pliegues` (1), `h_val` (1) |

El modo `"prediccion"` funciona así:

1. Se reserva el último `frac_val` del entrenamiento (al menos `2·pliegues` curvas) y se parte en
   `pliegues` bloques consecutivos $[a,b)$.
2. Para cada candidato $k=1,\dots,$`max_componentes` y cada bloque se ajusta con $X_1,\dots,X_a$ y
   se pronostica cada curva del bloque a `h_val` pasos (iterado). La ventana de ajuste se expande de
   un bloque al siguiente.
3. Gana el menor RMSE_F sobre todos los bloques. Los candidatos que no se pueden ajustar se saltan.
4. El modelo se reajusta con todo el entrenamiento y el $k$ ganador.

El modo varianza mide cuánto de la curva se reconstruye; el de predicción, cuánto ayuda cada
componente a pronosticar. Con curvas cuya varianza no se concentra en pocas direcciones, como los
retornos de 5 minutos, el primero llega al tope que se le ponga y el segundo se queda con muy pocas
componentes (ver [resultados con BTC](#resultados-de-referencia-con-btc)).

`seleccion_` guarda la tabla de la elección: `errores` ($\lbrace k:\mathrm{RMSE}_F\rbrace$) en modo
predicción y `varianza_acumulada` en modo varianza. Sin `p` ni `criterio`, las clases usan
`"varianza"`; los pipelines (`ajustar_far_fgarch`, `evaluar_far_fgarch`, `experimento.Configuracion`)
usan `"prediccion"` y lo exponen como `criterio_far` o `criterio`.

```python
FAR1Bosq(tau, p=3)                                             # "fijo"
FAR1Bosq(tau, criterio="varianza", varianza=0.95)              # "varianza" (el defecto sin p)
FAR1Bosq(tau, criterio="prediccion", max_componentes=10,
         frac_val=0.2, pliegues=3, h_val=1)                    # "prediccion"
```

Funciones sueltas: en `far_bosq`, `componentes_por_varianza(s, varianza, max_componentes)` y
`seleccionar_p(X, tau, p_max, ...)` (el modo predicción sin reajustar); en `comun`,
`validar_por_prediccion(X, tau, construir, candidatos, h, modo, frac_val, pliegues)`, que sirve para
cualquier modelo que cumpla el contrato. Gana el primer candidato, en el orden dado, cuyo error no
pasa del mínimo por $1+10^{-9}$ (`rtol`): con los candidatos de menor a mayor, un empate numérico
(un $d$ o un $k$ por encima del rango de las curvas, que sólo difieren por redondeo) se queda con el
más chico.

### FAR(p) sobre los scores

$$
X_t-\mu=\sum_{i\in\mathcal R}\Psi_i\,(X_{t-i}-\mu)+\varepsilon_t ,
$$

con `rezagos` un entero $p$ ($\mathcal R=\lbrace1,\dots,p\rbrace$) o una lista, por ejemplo `[1, 7]`
(rezago diario y semanal). `FARp` hace la misma FPCA, con los mismos tres modos para su número de
componentes $d$, y un VAR sobre los scores por mínimos cuadrados, sin intercepto porque los scores
están centrados:

$$
\xi_{t+1}\approx\sum_{i\in\mathcal R}A_i\,\xi_{t+1-i}.
$$

Hace falta $d\,\lvert\mathcal R\rvert\lt T-m-1$, con $m$ el rezago máximo. El pronóstico iterado
usa la matriz compañera; el directo reestima la regresión a horizonte $h$. `radio_espectral()` es el
de la compañera, y `predecir(X)` devuelve una fila por origen con historia completa, de forma
`(n - m + 1, G)`. Con `rezagos=1` coincide con `FAR1Bosq(..., metodo="mco")`.

`seleccionar_far_p(X, tau, p_max, varianzas=(0.90, 0.95, 0.99))` elige juntos los rezagos y la
proporción de varianza por validación hacia adelante; lo usa `pipelines.corrida.ajustar_far`.

```python
from model_times_series_fd.models.far.far_bosq import FARp

farp = FARp(tau, rezagos=[1, 7], criterio="prediccion", max_componentes=6).ajustar(X_ent)
farp.d_, farp.radio_espectral()
farp.predecir(X[n_ent - 7:-1]).shape             # (días de prueba, 288)
```

### Forma común de los tres estimadores

Las ecuaciones de Yule–Walker, $D=\Psi\,C_0$, dan $\Psi=D\,C_0^{-1}$, pero $C_0^{-1}$ no es acotado.
Bosq, Kargin–Onatski y la correlación canónica lo reemplazan por operadores de rango $k$ distintos
(en la notación de Kargin y Onatski, $C_0$ es $\Gamma$ y $D$ es ϝ), y los tres terminan en
la misma forma:

$$
\hat\Psi=\sum_{j\le k}a_j\otimes b_j,\qquad (a\otimes b)\,g=\langle g,b\rangle\,a ,
$$

con $b_j$ los **pesos** (qué combinación de la curva de hoy forma el factor $j$) y $a_j$ las
**cargas** (la curva que ese factor suma al pronóstico). La regresión de $X_{t+1}$ sobre los factores
$\langle X_t-\hat\mu,b_j\rangle$ da $\hat D\,B\,(B^\ast\hat C_0B)^{-1}B^\ast$, que se reduce a
$a_j=\hat D\,b_j$ cuando los $b_j$ son $\hat C_0$-ortonormales.

| Clase | Pesos $b_j$ | Cargas $a_j$ | `criterio_` |
|---|---|---|---|
| `FAR1Bosq` | $\hat v_j/\sqrt{\hat\lambda_j}$ | $\pi^k\hat D\,b_j$ | $\hat\lambda_j$: varianza de cada componente |
| `FactoresPredictivos` | $\hat C_\alpha^{-1/2}x_j$ | $\hat D\,b_j$ | $\sigma_j^2$: baja del ECM de cada factor |
| `FARCanonico` | pesos canónicos, $\hat C_\lambda$-ortonormales | regresión general | $r_j^2$: correlación canónica al cuadrado |

`FARp` usa los pesos de Bosq, con un par por rezago y componente, y las cargas de su VAR. Tras
`ajustar`, las cuatro clases exponen lo mismo:

- `pesos_` y `cargas_`, de forma `(k, G)`, como funciones de $\tau$. Con rezagos, `pesos_` apila un
  bloque por rezago, `(k, G·nrez)`, en el orden de `rezagos_`.
- `criterio_`: el vector completo, de mayor a menor.
- `nucleo(rezago)`: la matriz $G\times G$ de $\psi(\tau_i,s_l)=\sum_j a_j(\tau_i)\,b_j(s_l)$, con
  $(\Psi f)(\tau)=\int\psi(\tau,s)\,f(s)\,ds$. Por defecto, el primer rezago.
- `proporcion_explicada()`: la suma del criterio hasta $k$ sobre la suma total; en Bosq es
  `varianza_explicada()`.

Los momentos son los mismos en los tres, en las coordenadas $z_t=(X_t-\hat\mu)\sqrt w$:
$\hat C_0=Z^\top Z/T$ y $\hat D=Z_{t+1}^\top Z_t/(T-1)$. Con rezagos, $\hat C_0$ es la covarianza
del estado apilado $[z_t,z_{t-1},\dots]$. Con $k$ completo y $\alpha,\lambda\to0$, los tres dan el
Yule–Walker sin truncar, $\hat D\,\hat C_0^{-1}$.

En KO y la CCA, $k$ se recorta al rango numérico de $\hat D$ (valores singulares sobre $10^{-10}$
del mayor), y `d_` es el $k$ efectivo. Con curvas representadas en una base de $K$ funciones ese
rango es a lo más $K$, y más allá $\sigma_j=r_j=0$. En KO las direcciones de más no aportan nada. En
la CCA, en cambio, los $b_j$ serían direcciones arbitrarias del núcleo de $\hat D$ que, en la
regresión conjunta, inflan el radio espectral: en BTC, con $K=4$ y $k=24$, llegaba a 85.

### Factores predictivos de Kargin y Onatski

La FPCA trunca $\Psi$ a las direcciones de mayor *varianza* de $X_t$, que no tienen por qué ser las
que mejor *predicen*. `FactoresPredictivos` busca el operador de rango $k$ que minimiza el error de
predicción:

$$
\Psi_k=\arg\min_{\operatorname{rango}(\Psi)\le k}\ \mathbb E\,\big\lVert X_{t+1}-\mu-\Psi(X_t-\mu)\big\rVert^2 .
$$

Ese error es una constante más $\lVert\Psi\,C_0^{1/2}-D\,C_0^{-1/2}\rVert_{HS}^2$, así que $\Psi_k$
sale de la mejor aproximación de rango $k$ de $D\,C_0^{-1/2}$. El estimador del paper
(`estimador="kargin_onatski"`, el defecto) regulariza la inversa con $\alpha$:

$$
\hat C_\alpha=\hat C_0+\alpha I,\qquad
\hat\Phi_\alpha=\hat C_\alpha^{-1/2}\,\hat D^\ast\hat D\,\hat C_\alpha^{-1/2},\qquad
\hat\Phi_\alpha x_j=\sigma_j^2\,x_j ,
$$

$$
b_j=\hat C_\alpha^{-1/2}x_j,\qquad a_j=\hat D\,b_j,\qquad
\hat\Psi_{\alpha,k}=\sum_{j\le k}a_j\otimes b_j .
$$

$\hat C_\alpha^{-1/2}$ sale de `eigh`, y $x_j$ y $\sigma_j$ de la SVD de $\hat D\,\hat C_\alpha^{-1/2}$.
$\sigma_j^2$ (`criterio_`) es lo que baja el ECM de un paso al agregar el factor $j$; con $\alpha=0$
la igualdad es exacta en la muestra (Teorema 2 del paper).

| Opción | Valores |
|---|---|
| `estimador` | `"kargin_onatski"` (por defecto): la fórmula de arriba. `"rrr_ridge"`: la versión anterior del paquete, ridge $B_\alpha=(S^\top S+\lambda I)^{-1}S^\top Y$ sobre los estados $S$ y rango reducido sobre los ajustados $SB_\alpha$. Usa $\hat C_\alpha^{-1}\hat C_0\,\hat C_\alpha^{-1}$ donde el paper usa $\hat C_\alpha^{-1}$, así que coincide con él sólo con $\alpha=0$; se conserva sin cambios para reproducir corridas viejas |
| `escala_alpha` | `"traza"` (por defecto): $\alpha\,\operatorname{tr}(\hat C_0)/\dim$, relativo a la varianza media por coordenada. `"absoluta"`: $\alpha$ tal cual, la escala del paper. El $\alpha=0.73$ del paper está en la escala absoluta de sus datos y no se traslada a la relativa |

`seleccionar_factores(X, tau, ks=(1, 2, 3), alphas=(1e-3, 1e-2, 1e-1, 1.0))` elige $(k,\alpha)$ con
`validar_por_prediccion`, con los mismos `frac_val`, `pliegues` y `h_val` del FAR, y devuelve un dict
que arma el modelo con `FactoresPredictivos(tau, **hp)`. `direcciones_` son las cargas con norma uno,
y `varianza_explicada()` queda como alias de `proporcion_explicada()`.

```python
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores

hp, errores = seleccionar_factores(X_ent, tau, ks=(1, 2, 3), alphas=(1e-2, 1e-1, 1.0))
ko = FactoresPredictivos(tau, **hp).ajustar(X_ent)
pred_ko = ko.predecir(X[n_ent - 1:-1])
ko.criterio_[:3], ko.proporcion_explicada()      # sigma_j^2 y su proporción
FactoresPredictivos(tau, 2, 0.1, estimador="rrr_ridge").ajustar(X_ent)   # la versión anterior
```

### Correlación canónica funcional

`FARCanonico` (Leurgans, Moyeed y Silverman, 1993) toma las combinaciones de la curva de hoy cuyo
puntaje está más correlacionado con alguna combinación de la de mañana,
$\max\operatorname{corr}(\langle X_t,b\rangle,\langle X_{t+1},c\rangle)$. Optimizando $c$ queda el
problema generalizado

$$
\hat D^\ast\hat C_\lambda^{-1}\hat D\,b=r^2\,\hat C_\lambda\,b,\qquad \hat C_\lambda=\hat C_0+\lambda P ,
$$

con $P$ la penalización de curvatura, $\langle b,Pb\rangle=\int b''(\tau)^2\,d\tau$, armada con la
segunda diferencia sobre la grilla (`penalizacion_curvatura`). Sin ella el problema está mal puesto:
la correlación se acerca a 1 con direcciones rugosas de varianza mínima. Se resuelve con
$\hat C_\lambda^{-1/2}$ (`eigh`) y una SVD, y se toman los $k$ primeros $r_j^2$. Como los pesos son
$\hat C_\lambda$-ortonormales y no $\hat C_0$-ortonormales, el operador es la regresión general sobre
los factores:

$$
\hat\Psi=\hat D\,B\,(B^\ast\hat C_0B)^{-1}B^\ast,\qquad
\text{cargas}=\text{columnas de }\hat D\,B\,(B^\ast\hat C_0B)^{-1}.
$$

`criterio_` son los $r_j^2$, que **no** miden la baja del ECM: un factor muy correlacionado pero de
varianza mínima predice poco. `suavidad` es $\lambda$; con `escala_suavidad="traza"` (por defecto)
se lee relativo, $\lambda\,\operatorname{tr}(\hat C_0)/\operatorname{tr}(P)$, y con `"absoluta"` tal
cual. `seleccionar_canonico(X, tau, ks=(1, 2, 3), suavidades=(1e-4, 1e-2, 1, 1e2, 1e4))` elige
$(k,\lambda)$ igual que `seleccionar_factores`.

```python
from model_times_series_fd.models.far.far_cca import FARCanonico, seleccionar_canonico

hc, errores_cca = seleccionar_canonico(X_ent, tau)
cca = FARCanonico(tau, **hc).ajustar(X_ent)
cca.criterio_[:3], cca.nucleo().shape            # r_j^2 y el núcleo (288, 288)
```

**Qué elige cada uno.** El test `test_estimadores_far.py` usa tres direcciones: la primera con mucha
varianza y sin dinámica, la segunda con $\rho=0.9$ y la tercera con $\rho=0.95$ pero varianza mínima.
Con $k=1$, Bosq toma la primera (su ECM es el de pronosticar la media), Kargin–Onatski la segunda y la
CCA la tercera, y el ECM queda KO $\lt$ CCA $\lt$ Bosq.

---

## Modelos para la varianza

### FGARCH(1,1)

**Modelo** (Aue, Horváth y Pellatt, 2017). Para una curva de media cero $y_t$ (los retornos, o el
residuo de un modelo de media):

$$
y_t(\tau)=\sigma_t(\tau)\,\varepsilon_t(\tau),\qquad \mathbb E\,\varepsilon_t^2(\tau)=1,
$$

$$
\sigma_t^2(\tau)=\delta(\tau)+\int_0^1\alpha(\tau,s)\,y_{t-1}^2(s)\,ds+\int_0^1\beta(\tau,s)\,\sigma_{t-1}^2(s)\,ds ,
$$

con $\delta\ge0$ y núcleos $\alpha,\beta\ge0$ (operadores que mandan funciones no negativas en no
negativas). La versión con exógena (FGARCH-X) suma $\int_0^1\gamma(\tau,s)\,Z_{t-1}(s)\,ds$.

**Proyección sobre una base** (sec. 3 del paper). Con $\phi=(\phi_1,\dots,\phi_M)^\top$,

$$
\delta=\phi^\top d,\qquad
\alpha(\tau,s)=\phi(\tau)^\top A\,\phi(s),\qquad
\beta(\tau,s)=\phi(\tau)^\top B\,\phi(s),\qquad
\gamma(\tau,s)=\phi(\tau)^\top C\,\phi(s).
$$

Con $u_t=\langle y_t^2,\phi\rangle$, $v_t=\langle\sigma_t^2,\phi\rangle$, $z_t=\langle Z_t,\phi\rangle$,
la matriz de Gram $\mathcal G=\langle\phi,\phi^\top\rangle$ y $\sigma_t^2=\phi^\top s_t$, el modelo
queda lineal en las proyecciones:

$$
s_t=d+A\,u_{t-1}+B\,v_{t-1}\;\big[+\,C\,z_{t-1}\big],\qquad v_t=\mathcal G\,s_t .
$$

Con base ortonormal ($\mathcal G=I$) es la ecuación (3.3) del paper. Son $M+2M^2$ parámetros
($M+3M^2$ con exógena; `n_parametros()`).

**Mínimos cuadrados** (`estimador="mco"`, por defecto). Como
$\mathbb E[u_t\mid\mathcal F_{t-1}]=v_t$, el paper estima minimizando la distancia entre las
proyecciones observadas y las del modelo, con la recursión iterada hacia atrás hasta el inicio de la
muestra (la versión truncada de su ecuación (3.5)):

$$
\hat\theta=\arg\min_\theta\ \frac1N\sum_t\big\lVert L^{-1}u_t-L^\top s_t(\theta)\big\rVert^2,
\qquad \mathcal G=LL^\top ,
$$

es decir, $\lVert u_t-v_t\rVert^2$ medida en coordenadas ortonormalizadas. Con $\mathcal G=I$ es
exactamente el criterio del paper, $\sum_{t\ge2}\lVert u_t-s_t\rVert^2$, y no depende de la base
dentro de un mismo span. El pasado no observado sólo entra por el arranque de la recursión, que fija
`inicio`:

| `inicio` | Arranque | Lectura |
|---|---|---|
| `"intercepto"` (por defecto) | $\hat s_1=(I-B\mathcal G)^{-1}(d+C\bar z)$ | la suma del intercepto, $\sum_{\ell\ge1}(B\mathcal G)^{\ell-1}d$, es infinita y no necesita datos; sólo se trunca la de $y^2$. Reproduce la Tabla 4.1 del paper |
| `"cero"` | $\hat s_1=0$ | trunca también el intercepto, como la fórmula impresa; sube $\hat d$ y $\hat A$ y baja $\hat B$ |
| `"media"` | $\hat s_1=d+(A+B)\bar u+C\bar z$ | arranca como el filtro, desde la media de entrenamiento, y la suma incluye $t=1$ |

Detalles numéricos:

- L-BFGS-B con gradiente exacto (recursión adjunta hacia atrás), sobre datos reescalados.
- Con base no negativa se imponen $d,A,B,C\ge0$ (`positividad`, activa por defecto si
  $\Phi\ge0$); con base con signos no hay cotas.
- El criterio no es convexo y su valle es angosto cerca de la raíz unitaria: L-BFGS-B se reinicia
  desde el óptimo, hasta dos veces, mientras mejore.
- La recursión $s_t=c_t+B\mathcal G\,s_{t-1}$ y su adjunta son filtros lineales que se evalúan por
  doblado: $\log_2 n$ productos matriciales en vez de un bucle de $n$ pasos.
- Si $\rho(B\mathcal G)\ge1$ con el arranque `"intercepto"`, o si la recursión diverge, el criterio
  vale $+\infty$.

**Intercepto** (`intercepto`). Con `"mco"` (por defecto), $d$ sale de los mínimos cuadrados junto con
$A$ y $B$. Con `"media"` se usa la alternativa del paper (sec. 4):

$$
\tilde\delta=\overline{y^2}-(\hat\alpha+\hat\beta)\,\overline{y^2},
\qquad\text{es decir}\qquad
\tilde\delta(\tau)=\overline{y^2}(\tau)-\phi(\tau)^\top(\hat A+\hat B)\,\bar u ,
$$

que ancla la media de largo plazo del modelo a la curva media de $y^2$ del entrenamiento. La parte de
$\tilde\delta$ dentro del span de la base va a `d_`; la ortogonal (`delta_fuera_`) se suma a toda
varianza, así que no queda atrapada en el span. Es el defecto de `con_fpca` y no está definido con
exógena.

**Cuasi-verosimilitud** (`estimador="qml"`, extensión que no está en el paper), sobre las proyecciones:

$$
\frac1T\sum_t\sum_{j=1}^{M}\Big(\frac{u_{tj}}{v_{tj}}+\log v_{tj}\Big).
$$

Exige base no negativa (para que $v_{tj}\gt0$), $d\gt0$ y $A,B,C\ge0$, y usa el mismo optimizador
con gradiente exacto.

### Bases

| Constructor | Base | Signo | Notas |
|---|---|---|---|
| `FGARCH11.con_bsplines(tau, M, grado=3)` | B-splines con nudos equiespaciados | $\ge0$ | Gram banda, cotas de positividad, admite QML y exógena. Es la base por defecto de los pipelines |
| `FGARCH11.con_fourier(tau, M)` | Fourier, $M$ impar | con signos | sólo mínimos cuadrados |
| `FGARCH11.con_fpca(tau, Y_ent, M=None, varianza=0.9, max_componentes=5)` | autofunciones de $\hat D_n$ | con signos | la propuesta del paper. Sin `M`, el menor que explica `varianza` de la variabilidad de $y^2$; `intercepto="media"` por defecto |
| `FGARCH11(tau, Phi)` | matriz propia `(G, M)` | — | positividad si `Phi >= 0` |
| `FGARCH11.forma_escalar(tau, Y_ent)` | $\kappa(\tau)=\overline{y^2}(\tau)$, $M=1$ | $\ge0$ | gemela escalar: $\sigma_t^2(\tau)=\kappa(\tau)\,s_t$ |
| `FGARCH11.con_base(tau, base, M, Y_ent)` | por nombre: `"bspline"`, `"fourier"`, `"fpca"` | | la usan los pipelines |

$\hat D_n$ es la covarianza empírica de los cuadrados (ecuación (3.8) del paper), calculada sólo con
el entrenamiento:

$$
\hat D_n(t,s)=\frac1n\sum_{i=1}^{n}\big(y_i^2(t)-\overline{y^2}(t)\big)\big(y_i^2(s)-\overline{y^2}(s)\big).
$$

Con una base con signos, $\sigma^2=\phi^\top s$ puede salir $\le0$ donde $\Phi\lt0$. Los valores bajo
`piso_` ($10^{-8}$ veces la media de $y^2$) se llevan a ese piso, y `frac_piso_` cuenta qué fracción
de los puntos $(t,\tau)$ de entrenamiento quedó ahí.

### Elección de M

`pipelines.fgarch.elegir_M(Y_ent, tau, candidatos=(4, 6, 8), frac_val=0.2, base="bspline",
criterio="prediccion")`:

- `"prediccion"` (por defecto): cada candidato se ajusta con el primer `1 - frac_val` del
  entrenamiento (la base FPCA, si la hay, sale de ese tramo), se filtra el resto y se mide el QLIKE de
  la varianza a un paso; gana el menor. Los $M$ que no se pueden ajustar se saltan.
- `"varianza"` (sólo con `base="fpca"`): el menor $M$ cuyas autofunciones de $\hat D_n$ explican
  `varianza` (0.9) de la variabilidad de $y^2$, con tope `max(candidatos)`.

### Filtrado, pronóstico y bandas

Tras el ajuste quedan fijos los parámetros y los cuantiles de $\hat\varepsilon=y/\hat\sigma$ (los
residuos estandarizados de entrenamiento, `E_ent_`). El filtro avanza con información hasta $t$ y
arranca en $\bar u$ del entrenamiento.

- `varianza_en_muestra(Y)`: la fila $t$ es $\hat\sigma^2_{t\mid t-1}$.
- `pronostico_varianza(Y, h)`: la fila $t$ es $\hat\sigma^2_{t+h\mid t}$. Para $h\gt1$ se itera
  $s\leftarrow d+C\bar z+(A+B)\mathcal G\,s$, porque $\mathbb E[u\mid\mathcal F]=v$.
- `intervalos(Y, h, nivel, tipo)`: `(0, li, ls)`, con $\hat\sigma_{t+h\mid t}(\tau)$ por los cuantiles
  de $\hat\varepsilon$, puntuales o simultáneos como en el FAR. Para $h\gt1$ es una aproximación
  (cuantiles a un paso).
- Núcleos estimados: `omega()` ($\hat\delta$), `nucleo_alpha()`, `nucleo_beta()` y `nucleo_gamma()`.

### Estacionariedad

- `persistencia()`: radio espectral de $(A+B)\mathcal G$, el operador que gobierna
  $\mathbb E\,v_t$. Menor que 1 es la condición para que la varianza media sea finita (como
  $\alpha+\beta\lt1$ en el GARCH escalar); `ajustar` avisa si no se cumple. Con colas pesadas no basta.
- `exponente_lyapunov("hs")`: $\mathbb E\log\lVert\gamma_0\rVert_S$, con
  $\gamma_t(\tau,s)=\alpha(\tau,s)\,\varepsilon_t^2(s)+\beta(\tau,s)$ y la norma de Hilbert–Schmidt.
  Es la condición (2.1) del Teorema 2.1 del paper: si es negativa, hay una única solución
  estrictamente estacionaria. Es suficiente pero no necesaria, y con $\varepsilon$ rugoso es muy
  conservadora, porque $\lVert\alpha\,\varepsilon^2\rVert_S$ crece con $\sqrt{\mathbb E\,\varepsilon^4}$
  aunque la integral promedie el ruido.
- `exponente_lyapunov("producto")`: el exponente de Lyapunov superior,
  $\lim_n\frac1n\log\lVert\gamma_n\cdots\gamma_1\rVert$, estimado iterando un vector en las $M$
  coordenadas de la base con los $\hat\varepsilon$ de entrenamiento. Es a lo más el de `"hs"` y es el
  que decide; `ajustar` avisa si es $\ge0$.

### FGARCH-X

`exogena=True` añade una curva exógena no negativa $Z_t$ (el volumen, por ejemplo), rezagada: $Z_t$
informa $\sigma^2_{t+1}$. Se normaliza por su media de entrenamiento, y `nucleo_gamma()` queda en esas
unidades. Exige base no negativa y positividad. Se usa con `ajustar(Y, Z)` y
`pronostico_varianza(Y, h, Z)`.

### Referencias de varianza y diagnóstico

- `VarianzaConstante`: $\sigma^2(\tau)$ es la media de $y^2$ en el entrenamiento.
- `EWMAFuncional(tau, lam=0.94)`: RiskMetrics por punto,
  $\sigma_t^2(\tau)=\lambda\,\sigma_{t-1}^2(\tau)+(1-\lambda)\,y_{t-1}^2(\tau)$, sin estimación.
- `FGARCH11.forma_escalar`: la gemela escalar.

Todas comparten la interfaz `ModeloVarianza` (`pronostico_varianza`, `varianza_en_muestra`,
`intervalos`). Para el diagnóstico, que no es parte de las métricas de la tesis:
`qlike_f(Y, S2, tau)`, igual a $\frac1n\sum_t\int\big(y_t^2/\hat\sigma_t^2+\log\hat\sigma_t^2\big)\,d\tau$
(menor es mejor), y `ljung_box(x, rezagos=10)` sobre una serie escalar, por ejemplo
$\int\hat\varepsilon_t^2$.

El módulo `garch_funcional` se reparte en `base` (interfaz), `recursion` (recursión y criterios MCO y
QML con gradiente exacto), `estimacion` (valores iniciales, L-BFGS-B, reinicios), `proyeccion`
(autofunciones de $\hat D_n$), `fgarch` (la clase), `referencias` y `diagnostico`.

```python
from model_times_series_fd.models.garch_funcional import FGARCH11, qlike_f

Y = 1e4 * curvas_por_unidad(velas, "1D", "5min", "retorno")[0]    # retornos de 5 min, en puntos base
Y_ent = Y[:n_ent]

m = FGARCH11.con_bsplines(tau, M=6).ajustar(Y_ent)                 # mínimos cuadrados del paper
m.persistencia(), m.exponente_lyapunov("producto"), m.exponente_lyapunov("hs")
S2 = m.pronostico_varianza(Y, h=1)                                  # fila t: sigma^2_{t+1|t}
qlike_f(Y[n_ent:], S2[n_ent - 1:-1], tau)
_, li_y, ls_y = m.intervalos(Y, h=1, nivel=0.95)                    # banda de y_{t+1}, media cero

FGARCH11.con_bsplines(tau, 8, estimador="qml").ajustar(Y_ent)      # cuasi-verosimilitud
FGARCH11.con_bsplines(tau, 6, inicio="cero").ajustar(Y_ent)        # fórmula impresa del paper
FGARCH11.con_fpca(tau, Y_ent, varianza=0.9).ajustar(Y_ent)         # autofunciones de D_n (avisa con BTC)

V = curvas_por_unidad(velas, "1D", "5min", "volumen")[0]
mx = FGARCH11.con_bsplines(tau, 6, exogena=True).ajustar(Y_ent, V[:n_ent])
S2x = mx.pronostico_varianza(Y, 1, Z=V)
```

---

## Media y varianza juntas

`pipelines.far_fgarch.ajustar_far_fgarch(Y, unidades, tau, corte, ...)` encadena los dos modelos a un
paso:

1. Entrenamiento son las unidades antes de `corte` (una fecha, con o sin zona horaria); prueba, el
   resto.
2. FAR(1) de Bosq con $k$ elegido en el entrenamiento (`criterio_far`: `"prediccion"`, con candidatos
   $1,\dots,$`p_max`, o `"varianza"`, con `varianza_far`). Queda fijo.
3. Residuos $e_t=Y_t-\hat Y_{t\mid t-1}$. Con los de entrenamiento se elige $M$ (`criterio_M`) y se
   ajustan el FGARCH y las referencias (homocedástica, EWMA 0.94 y escalar).
4. El filtro de varianza avanza con parámetros fijos e información hasta $t$.
5. La banda de $Y_{t+1}$ es $\hat Y_{t+1\mid t}+\hat\sigma_{t+1\mid t}(\tau)$ por los cuantiles de
   $\hat\varepsilon$, puntual y simultánea.

Opciones: `p_max=8`, `candidatos=(4, 6, 8)`, `nivel=0.95`, `criterio_far`, `varianza_far=0.95`,
`base` (`"bspline"`, `"fourier"` o `"fpca"`), `criterio_M`, `varianza_M=0.9`, y las que pasan tal
cual a `FGARCH11`: `estimador`, `inicio`, `intercepto` y `maxiter`. Devuelve un dict con `far`,
`varianzas`, `tabla` (las 10 métricas más QLIKE, por varianza y banda), `diag` (p, M, persistencia,
exponentes de Lyapunov, `frac_piso` y Ljung–Box de $e^2$ y $\hat\varepsilon^2$), `tabla_p`, `tabla_M`,
`E`, `eps`, `s2` y `bandas`: todo lo que piden los gráficos de `graphics.fgarch`.

`pipelines.fgarch` trae dos evaluaciones más:

- `evaluar_far_fgarch`: medias {cero, FAR de Bosq, FAR de KO} × varianzas {homocedástica, EWMA,
  escalar, FGARCH} × bandas {puntual, simultánea}, con las 10 métricas.
- `evaluar_fgarch`: sólo la varianza (media cero), en varios horizontes (`horizontes=(1, 5)`) y con
  o sin exógena `Z`. La tabla trae QLIKE, RMSE de la varianza, PICP puntual y simultánea, MPIW,
  Winkler y el p-valor de Ljung–Box de $\hat\varepsilon^2$.

```python
from model_times_series_fd.pipelines.far_fgarch import ajustar_far_fgarch
from model_times_series_fd.pipelines.fgarch import evaluar_far_fgarch, evaluar_fgarch

res = ajustar_far_fgarch(Y, unidades, tau, "2025-01-01")           # FAR por predicción, B-splines, MCO
res["diag"]
res["tabla"].query("banda == 'puntual'")[["varianza", "picp", "mpiw", "winkler", "qlike"]]

ajustar_far_fgarch(Y, unidades, tau, "2025-01-01", criterio_far="varianza", varianza_far=0.95)
ajustar_far_fgarch(Y, unidades, tau, "2025-01-01", base="fpca", criterio_M="varianza")
ajustar_far_fgarch(Y, unidades, tau, "2025-01-01", estimador="qml")

evaluar_far_fgarch(Y, unidades, tau, "2025-01-01")["tabla"]
evaluar_fgarch(Y, unidades, tau, "2025-01-01", Z=V, horizontes=(1, 5))["tabla"]
```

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

evaluar(X[n_ent:], pred, tau, li, ls, nivel=0.95)
evaluar_ventanas(X[n_ent:], pred, tau, w=30, li=li, ls=ls, nivel=0.95)
```

### Protocolo

- **Look-ahead**: la FPCA, la media, los operadores y los hiperparámetros salen sólo del
  entrenamiento; el pronóstico de $t+1$ usa información hasta $t$.
- **Iterado contra directo**: a horizontes largos se comparan los dos.
- **Truncamiento**: el número de componentes y $M$ se deciden sólo con el entrenamiento.
- **Misma partición y misma grilla** para todos los modelos, y contra las referencias simples (media
  de entrenamiento, curva cero, persistencia) y la gemela escalar cuando existe.

### Gemelas escalares

`models/gemelas` tiene modelos sin estructura funcional con el mismo contrato `ModeloFAR`, así que
comparten con el FAR la alineación de los pronósticos y las bandas (cuantiles de los residuos de
entrenamiento). Ninguno distingue modo (`modos = ("iterado",)`).

| Clase | Pronóstico de $X_{t+h}$ |
|---|---|
| `Media` | la curva media de entrenamiento |
| `Ingenuo(estacion=1)` / `Ingenuo(estacion=7)` | persistencia $X_t$ / semanal $X_{t+h-7\lceil h/7\rceil}$ |
| `T1Nivel` | AR sobre el nivel $y_t=\int X_t$, con la forma de la media: $\hat\mu+(\hat y_{t+h}-\bar y)$, iterado |
| `T2UltimoValor` | MCO por $\tau$ sobre el último valor del día $X_t(\tau_G)$ y sus rezagos, directo por $h$ |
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
`etapas.resumen_principal` junta, por horizonte y modo, el error del modelo principal, la mejor gemela
en la prueba (un rival conservador, porque se elige mirando la prueba) y Diebold–Mariano contra ella.

Para medir cuánto depende un resultado de unos pocos días, `etapas.sin_atipicos(unidades, i_ini, dias,
desfases)` arma una máscara de la prueba sin los días atípicos ni los $d+k$, $k$ en `desfases`, cuyo
pronóstico parte de un estado con un día atípico. `etapas.subconjunto(ev, mascara, tau)` recalcula la
evaluación sólo en esos días. Es un análisis ex post: los días salen de `datos.atipicos` sobre la serie
completa y no se usan para ajustar ni para elegir nada.

### Pipelines de evaluación

| Pipeline | Qué hace |
|---|---|
| `etapas` | las etapas de los notebooks por método: `comparar_bases` (error de reconstrucción contra $K$), `representar` ($K$ por GCV o varianza con el entrenamiento), `estacionalidad_semanal`, `evaluar_modelos` (todos los modelos ya ajustados, por $h$, modo y banda, con ventanas móviles y pérdidas diarias), `unir_evaluaciones`, `resumen_por_horizonte`, `pruebas_dm`, `resumen_principal`, `sin_atipicos` y `subconjunto` (sensibilidad sin días atípicos), `ljung_box_residuos`, `guardar_configuracion` |
| `corrida.ajustar_far`, `corrida.evaluar_corrida` | un ajuste con todo el entrenamiento: `FARp` con rezagos y proporción de varianza elegidos en validación; evalúa el FAR iterado y directo, con banda puntual y simultánea, contra media, cero y persistencia |
| `rodante.pronostico_rodante`, `rodante.tabla_rodante` | en cada origen reajusta con las últimas `ventana` curvas y pronostica $t+1,\dots,t+H$; `fabrica` acepta cualquier modelo con la interfaz del FAR |
| `experimento.Configuracion`, `ejecutar`, `resumen` | experimento rodante configurable: fechas, ventana, `metodo` (`"bosq"` o `"ko"`), curva, suavizado opcional y `criterio` / `varianza` del FAR. Los hiperparámetros se eligen en la primera ventana y quedan fijos |
| `fgarch.evaluar_fgarch` | varianza con media cero, varios horizontes, con o sin exógena |
| `fgarch.evaluar_far_fgarch` | medias × varianzas × bandas, con las 10 métricas |
| `far_fgarch.ajustar_far_fgarch` | FAR + FGARCH a un paso, con todo lo que piden los gráficos |
| `pronostico.alinear`, `pronostico_modelo`, `referencias` | alinean los pronósticos por día objetivo y arman las referencias |

```python
from model_times_series_fd.pipelines.experimento import Configuracion, ejecutar, resumen

cfg = Configuracion(inicio="2024-01-01", fin="2024-12-31", ventana=200, metodo="bosq",
                    curva="log_apertura", criterio="prediccion")
res_rod = ejecutar(velas, cfg)
resumen(res_rod)
```

---

## Datos y curvas

**Tres conjuntos.** `datos.cargar_conjunto(nombre, corte=None, **opciones)` devuelve un `Conjunto`
con las curvas `X` $(T, G)$, los días `unidades`, la grilla `tau`, los días `incompleto` y `corte`,
el primer día de prueba; `i_ini` es el número de días de entrenamiento y `revisar()` resume huecos de
calendario, duplicados, valores no finitos y días incompletos. `atipicos(X, unidades, tau)` marca los
días cuyo nivel se aleja del de su mismo día de la semana (±4 semanas) más de 4 desviaciones robustas.

| `nombre` | Curva por defecto | $G$ | Días | Entrenamiento / prueba |
|---|---|---|---|---|
| `"btc"` | BTCUSDT `log_vol` a 1 h, día UTC; los intervalos sin velas (piso de `log_vol`) se interpolan en $\tau$ | 24 | 2435 | 1827 / 608, corte 2025-01-01 |
| `"beijing"` | log PM2.5 horario, promedio de las 12 estaciones | 24 | 1461 | 1096 / 365, corte 2016-03-01 |
| `"electricidad"` | log MW de los 159 clientes activos en 2012–2014 | 24 | 1096 | 731 / 365, corte 2014-01-01 |

En electricidad (`datos/electricidad.py`) el sello del archivo marca el fin de cada cuarto de hora; se
suman los clientes con datos antes de 2012 y hasta el 2014-12-31, y se corrige el cambio de hora, que
el archivo trae sin ajustar: en marzo, cuatro cuartos casi en cero se interpolan; en octubre, cuatro
cuartos con dos horas sumadas se dividen por dos. Las opciones de `CONJUNTOS` (curva, frecuencia,
corte, ...) se reemplazan con `**opciones`.

`datos.leer_velas()` lee las velas de 5 minutos (índice UTC) y las lleva a un calendario completo: los
huecos se rellenan con el último precio (causal), la actividad queda en cero y se marcan en `hueco`.
`curvas_por_unidad(velas, unidad="1D", frecuencia="1h", curva="log_apertura")` devuelve
`(X, unidades, tau, incompleto)`: cada unidad (un día) se parte en $G$ intervalos de `frecuencia`,
$\tau_g=g/G$ es el cierre del intervalo $g$, y cada fila usa sólo velas de su propia unidad. Con
`"1D"` y `"5min"`, $G=288$.

| `curva` | Definición |
|---|---|
| `"log_apertura"` | $\log P(\tau)-\log P_{\text{apertura}}$; empieza cerca de 0 |
| `"retorno"` | retorno logarítmico por intervalo, la diferencia de `log_apertura` (el primero contra la apertura) |
| `"cambio_apertura"` | $P(\tau)-P_{\text{apertura}}$, en dólares |
| `"nivel"` | $P(\tau)$, en dólares |
| `"volumen"`, `"volumen_usd"`, `"n_trades"` | suma por intervalo ($\ge0$); sirven de exógena |
| `"log_vol"` | $\tfrac12\log$ de la varianza realizada de los retornos de 5 min del intervalo (piso $10^{-12}$) |

**Suavizado en una base** (`bases/`). `Suavizador` ajusta cada curva por separado por mínimos
cuadrados en la métrica $L^2(w)$, $c=\arg\min\lVert x-\Phi c\rVert_w^2$. Hay dos bases:
`BaseBSpline(tau, K, grado=3)` (nudos interiores equiespaciados, Gram banda) y `BaseFourier(tau, K)`
($K$ impar; el período es el largo de la grilla más un paso, y una curva que no vuelve a su valor
inicial deja error de borde). `elegir_K(X_ent, fabrica, candidatos)` elige $K$ por GCV promedio,
$\lVert x-Hx\rVert_w^2/(1-K/G)^2$, sobre las curvas de entrenamiento. Como cada día se suaviza sólo
con sus propios puntos, no hay look-ahead entre días; lo único que se elige con datos es $K$.
`BaseFPCA(tau, K).ajustar(X_ent)` usa como base las $K$ primeras autofunciones de la covarianza de
entrenamiento ($x\approx\hat\mu+\sum_{k\le K}\langle x-\hat\mu,v_k\rangle v_k$): comprime al máximo, pero
sus funciones son globales y dependen de los datos, y no tiene GCV ($K$ por varianza explicada).
`etapas.comparar_bases` compara las tres bases según $K$ y `etapas.representar` aplica la elegida.

```python
from model_times_series_fd.bases.bsplines import BaseBSpline
from model_times_series_fd.bases.suavizado import elegir_K

K, gcv = elegir_K(X_ent, lambda K: BaseBSpline(tau, K), range(4, 145))      # como experimento: 4..G/2
X_suave = BaseBSpline(tau, K).suavizar(X)
```

**Ponderar tramos de $\tau$.** Un `Dominio` lleva la grilla y los pesos a la vez:

```python
import numpy as np
from model_times_series_fd.utils.quadrature import Dominio

dom = Dominio(tau, pesos_tau=np.where(tau > 0.5, 2.0, 1.0))        # la segunda mitad del día pesa el doble
far_w = FAR1Bosq(dom, p=3).ajustar(X_ent)
evaluar(X[n_ent:], far_w.predecir(X[n_ent - 1:-1]), dom)
```

---

## Gráficos, notebooks y reportes

- `graphics.etapas` sirve a los notebooks por método: `curvas_y_nivel`, `error_por_K`, `nucleo`
  (mapa de $\psi(\tau,s)$) y, con el dict de `evaluar_modelos`, `metricas_por_horizonte`,
  `pronostico_en_secuencia`, `metrica_en_ventanas`, `perdida_acumulada` y `error_por_tau`. Con
  `ponderar=True`, `nucleo` dibuja $\psi(\tau,s)\,w(s)/\bar w$, el peso de $X(s)$ en el pronóstico.
  En KO y la CCA ese peso es suave, y $\psi$ sale doble en las columnas de los bordes de $s$, donde
  el peso trapezoidal es la mitad.
- `graphics.far` recibe el dict de `experimento.ejecutar`: `linea_de_tiempo`, `dia_pronosticado`,
  `pronostico_en_secuencia`, `error_relativo_diario`, `diagnostico_reajustes`,
  `cobertura_por_ventana` y `resumen_visual`.
- `graphics.fgarch` recibe el dict de `ajustar_far_fgarch`: `autofunciones_far`, `parametros_fgarch`
  ($\hat\omega$, $\hat\alpha$, $\hat\beta$), `volatilidad_en_el_tiempo`, `perfiles_de_volatilidad`,
  `dias_con_banda`, `acf_cuadrados` y `metricas_varianza`.

```python
import matplotlib.pyplot as plt
from model_times_series_fd.graphics import fgarch as gf

gf.parametros_fgarch(res)
gf.dias_con_banda(res, dias=5)
gf.metricas_varianza(res)
plt.show()
```

| Notebook | Contenido |
|---|---|
| `notebooks/01_FAR/01_FAR1_Bosq_BTC.ipynb` | FAR(1) de Bosq en experimento rodante sobre BTC; resultados en `reports/01_FAR1_Bosq_BTC/` |
| `notebooks/01_FAR/02_FAR1_KO_BTC.ipynb` | lo mismo con factores predictivos |
| `notebooks/02_FGARCH/03_FAR_FGARCH_BTC.ipynb` | FAR + FGARCH sobre los retornos de 5 min, entrenamiento antes de `CORTE` |
| `notebooks/03_FAR_por_metodo/05_FAR_Bosq.ipynb` | Bosq (`FAR1Bosq` por predicción y por varianza, `FARp` con rezagos {1, 7}) en los tres conjuntos |
| `notebooks/03_FAR_por_metodo/06_FAR_KO.ipynb` | factores predictivos de Kargin y Onatski, rezagos {1} y {1, 7}, en los tres conjuntos |
| `notebooks/03_FAR_por_metodo/07_FAR_CCA.ipynb` | CCA funcional, rezagos {1} y {1, 7}, en los tres conjuntos |

Los notebooks por método comparten estructura: **0** imports; **1** parámetros en una sola celda,
guardados en `artefact/reales/<NN>_<nombre>/config.json`; **2** datos y partición (`cargar_conjunto`,
revisión de huecos y atípicos); **3** base y representación, sólo con el entrenamiento
(`comparar_bases`, `representar`); **4** entrenamiento: hiperparámetros del método por validación hacia
adelante, con y sin la media del día de la semana, gemelas y diagnóstico (núcleo, radio espectral,
Ljung–Box de los residuos); **5** evaluación en la prueba contra referencias y gemelas (métricas por
horizonte, modo y banda, ventanas móviles, Diebold–Mariano, resumen contra la mejor gemela y su
sensibilidad sin días atípicos). La variante principal de cada conjunto es la de menor error de
validación, sin mirar la prueba.

Los notebooks sólo orquestan; el cálculo vive en el paquete. Los resultados van a
`reports/<NN>_<nombre>/`, una carpeta plana por notebook con su mismo nombre.

---

## Cómo se verificó

Los tests (`python -m pytest tests -q`) comprueban, entre otras cosas:

- **FAR.** `FAR1Bosq` coincide con $\pi^k\hat D\,\tilde C_0^{-1}$ armado aparte en la grilla, y sus
  autofunciones son ortonormales. En un FAR simulado recupera el predictor oráculo y gana a la media y
  a la persistencia; Yule–Walker y MCO casi coinciden; las bandas cubren cerca del nivel nominal. El
  modo varianza aplica la regla de la proporción acumulada, el modo predicción coincide con
  `seleccionar_p`, y un modelo espía confirma que la validación sólo ajusta con curvas anteriores a
  cada bloque. `FARp` con un rezago es `FAR1Bosq(metodo="mco")` y recupera un FAR(2).
- **Bosq, Kargin–Onatski y CCA** (`test_estimadores_far.py`, con las tres direcciones de arriba).
  Con $k=1$ cada método elige la suya y el ECM queda KO $\lt$ CCA $\lt$ Bosq. Cada factor de KO baja
  el ECM en $\sigma_k^2$ (Teorema 2). Con $k$ completo y $\alpha,\lambda\to0$ los tres núcleos
  coinciden con $\hat D\,\hat C_0^{-1}$. KO cumple la fórmula del paper y la CCA su problema
  generalizado; `"rrr_ridge"` reproduce bit a bit el estimador anterior; el núcleo reproduce el
  pronóstico, también por rezago; y nada de lo ajustado con las primeras $n_0$ curvas (ni los
  pronósticos y bandas desde esos orígenes) depende de las curvas posteriores. Con curvas de rango 3,
  KO y la CCA con $k=10$ dan bit a bit el modelo de $k=3$, con el radio espectral verdadero (antes del
  recorte, la CCA daba 1,54 en vez de 0,95). La validación hacia adelante desempata por el primer
  candidato y salta los errores no finitos.
- **Un paquete por método** (`test_far_contrato.py`). Importar `far_bosq`, `far_ko` o `far_cca`
  carga sólo ese paquete y `comun`; un modelo que define `ajustar` y `predecir` obtiene `residuos` e
  `intervalos` del contrato, y uno sin `predecir` no se puede instanciar. Al separar los paquetes,
  Bosq, `FARp` y KO `"rrr_ridge"` dieron los mismos pronósticos, residuos, bandas y selecciones, bit
  a bit, que antes de moverlos.
- **Factores predictivos.** Además, ganan donde la FPCA falla (una dirección con dinámica pero poca
  varianza) y quedan cerca del oráculo.
- **FGARCH.** Los gradientes exactos coinciden con diferencias finitas (MCO con los tres arranques,
  con exógena y con base con signos no ortonormal; QML). El criterio MCO es la fórmula del paper con
  base ortonormal y no cambia con la base dentro de un mismo span. La base FPCA son las autofunciones
  de $\hat D_n$, $\tilde\delta$ reproduce la media de largo plazo, el exponente `"producto"` de la
  gemela escalar es $\mathbb E\log\lvert a\,\varepsilon^2+b\rvert$, y los dos exponentes separan un
  ajuste estacionario de uno explosivo.
- **Pipelines.** Cambiar la prueba no mueve ningún parámetro (sin look-ahead); funcionan con cada
  base, con los dos modos del FAR, con QML y con cortes con o sin zona horaria.
- **Etapas, gemelas y conjuntos** (`test_etapas.py`, `test_conjuntos.py`). La FPCA reconstruye
  exacto con rango completo y sus autofunciones son ortonormales; `representar` elige el mismo $K$ y
  deja igual el entrenamiento aunque cambie la prueba; T3 recupera un AR por punto y T1 el nivel; las
  pérdidas, la estacionalidad semanal y la alineación de `evaluar_modelos` cuadran con el cálculo a
  mano; Diebold–Mariano con $h=1$ es la fórmula HLN y separa dos pronósticos con distinta pérdida;
  Ljung–Box distingue ruido de un AR. `resumen_principal` toma la mejor gemela de la prueba y su
  Diebold–Mariano; `sin_atipicos` saca también los días que parten de un atípico del entrenamiento, y
  `subconjunto` con todos los días reproduce la tabla original. Con los datos: 159 clientes y seis cambios de hora en
  electricidad (las curvas coinciden con las de los experimentos exploratorios), y las particiones y
  tamaños de los tres conjuntos.

**Tabla 4.1 del paper.** Mismo proceso generador que la sec. 4 del paper ($\delta=0.01$,
$\alpha=\beta=12\,t(1-t)\,s(1-s)$, innovaciones con $\mathrm{Cov}(\varepsilon(t),\varepsilon(s))=2^{-200\lvert t-s\rvert}$
en 285 puntos, $M=1$ con $\phi_1(t)=\sqrt{30}\,t(1-t)$), 200 repeticiones por tamaño. Media
(desviación) de las estimaciones; los valores poblacionales son $d_1=\sqrt{30}/600\approx0.009$ y
$a_{11}=b_{11}=0.4$.

| $n$ | | $\hat d_1$ | $\hat a_{11}$ | $\hat b_{11}$ |
|---|---|---|---|---|
| 300 | paper (1000 rep.) | 0.013 (0.003) | 0.420 (0.058) | 0.306 (0.086) |
| 300 | `inicio="intercepto"` | 0.013 (0.003) | 0.416 (0.059) | 0.304 (0.082) |
| 300 | `inicio="cero"` | 0.015 (0.004) | 0.444 (0.055) | 0.238 (0.085) |
| 600 | paper | 0.011 (0.002) | 0.412 (0.042) | 0.344 (0.064) |
| 600 | `inicio="intercepto"` | 0.011 (0.002) | 0.415 (0.041) | 0.351 (0.062) |
| 600 | `inicio="cero"` | 0.012 (0.002) | 0.434 (0.039) | 0.312 (0.063) |
| 1200 | paper | 0.010 (0.001) | 0.408 (0.028) | 0.369 (0.045) |
| 1200 | `inicio="intercepto"` | 0.010 (0.001) | 0.407 (0.026) | 0.375 (0.043) |
| 1200 | `inicio="cero"` | 0.010 (0.002) | 0.419 (0.025) | 0.352 (0.045) |

El arranque `"intercepto"` reproduce la tabla del paper; la fórmula impresa (`"cero"`) sesga más
$\hat b_{11}$, sobre todo con $n$ chico. El test `test_mco_reproduce_la_tabla_41_del_paper` repite una
versión corta (10 repeticiones, $n=600$).

---

## Resultados de referencia con BTC

Retornos de 5 minutos de BTCUSDT por día UTC ($G=288$, en puntos base), corte 2025-01-01: 1827 días
de entrenamiento y 608 de prueba, pronóstico a un paso. Es la llamada
`ajustar_far_fgarch(Y, unidades, tau, "2025-01-01")` de arriba, con sus defectos, más sus variantes.
Banda puntual al 95 %.

| Varianza del residuo del FAR | $M$ | PICP | MPIW | Winkler | QLIKE | persistencia | Lyapunov producto | Lyapunov HS |
|---|---|---|---|---|---|---|---|---|
| homocedástica | — | 0.981 | 77.3 | 91.3 | 6.514 | — | — | — |
| EWMA 0.94 | — | 0.948 | 55.6 | 81.9 | 6.275 | — | — | — |
| gemela escalar | 1 | 0.972 | 64.4 | 82.4 | 6.329 | — | — | — |
| FGARCH, B-splines, MCO (por defecto) | 6 | 0.957 | 55.5 | 77.1 | 6.110 | 0.889 | -0.17 | 1.12 |
| FGARCH, B-splines, QML | 8 | 0.953 | 52.9 | 76.1 | 6.052 | 0.937 | -0.26 | 0.85 |
| FGARCH, autofunciones de $\hat D_n$, MCO | 8 | 0.974 | 8145 | 8162 | 550463 | 0.878 | 11.38 | 13.06 |

- **FAR.** El modo predicción elige $k=1$: los errores de validación son casi planos (RMSE_F 16.607
  con $k=1$ y con $k=2$) y el FAR explica 4.9 % de la varianza; los retornos de 5 minutos casi no se
  pronostican en media. El modo varianza con 0.95 llega al tope `p_max=8` con sólo 16.8 % explicado,
  y su RMSE_F de prueba es algo peor (14.14 contra 14.10).
- **FGARCH por defecto.** Gana a las tres referencias en Winkler y QLIKE con una cobertura cercana a
  la nominal (0.957); la homocedástica sobrecubre (0.981) con bandas casi 40 % más anchas. Los
  residuos estandarizados ya no tienen autocorrelación en los cuadrados (p-valor de Ljung–Box 0.74 en
  entrenamiento y 0.48 en prueba, contra $p\approx0$ para $e^2$).
- **Elección de $M$.** En la validación, $M=8$ con mínimos cuadrados dio un QLIKE de $7.1\cdot10^4$
  (varianza casi nula en algún tramo) y quedó descartado; ganó $M=6$ (6.507 contra 6.528 de $M=4$).
- **QML** rinde algo mejor que los mínimos cuadrados (QLIKE 6.052 contra 6.110), y con QML la gemela
  escalar también mejora (6.131).
- **Estacionariedad.** El ajuste por defecto tiene exponente producto $-0.17$ (estacionario) pero HS
  $+1.12$: la condición del Teorema 2.1 falla por conservadora, no porque el modelo explote.
- **Base de autofunciones de $\hat D_n$.** Ocho autofunciones explican 84.8 % de la variabilidad de
  $y^2$ (la primera, 45 %), bajo el 90 % pedido, así que manda el tope $M=8$. El ajuste explota:
  exponente producto $+11.4$ aunque la persistencia sea 0.878, aviso de `ajustar` y bandas absurdas.

---

## Limitaciones y pendientes

- **Mínimos cuadrados en $M\gt1$.** El criterio es plano y multimodal, y $B$ queda débilmente
  identificado: distintos arranques o reinicios dan parámetros distintos con pronósticos de varianza
  muy parecidos.
- **$\sigma^2\approx0$.** Con algunos $M$, los mínimos cuadrados dejan la varianza casi nula en algún
  tramo de $\tau$ y el QLIKE de validación se dispara; `elegir_M` descarta esos candidatos.
- **Base FPCA con datos rugosos.** Con colas pesadas la covarianza de $y^2$ es casi plana y la base de
  autofunciones de $\hat D_n$ produce ajustes no estacionarios; el aviso de Lyapunov lo detecta y por
  eso la base por defecto es B-splines.
- **El 70 % del paper.** Con las innovaciones impresas ($2^{-200\lvert t-s\rvert}$) el primer
  autovalor de $\hat D_n$ no explica el 70 % que reporta la sec. 4; sólo se acerca con innovaciones
  mucho más suaves.
- **Bandas.** Se calibran con residuos de entrenamiento (dentro de muestra), y para $h\gt1$ el FGARCH
  usa los cuantiles a un paso.
- **Pendiente de implementar**: FPCA con modelos por score (Hyndman–Ullah), FPCA dinámica, predicción
  no paramétrica, pruebas de estacionariedad y de cambio estructural, cointegración funcional y las
  bases splinets y wavelets.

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

Todas las entradas están en `ref.bib` (Kargin y Onatski, Leurgans et al., Diebold y Mariano y Harvey
et al., verificadas en Crossref).
