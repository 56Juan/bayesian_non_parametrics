# 00_exp_btc — experimentos exploratorios FAR / FGARCH sobre BTCUSDT 5 min

Scripts (fuera del repo): `C:\Users\56jua\AppData\Local\Temp\claude\s\340385312121\scratchpad\btc\`
(`exp_media.py <curva>`, `exp_rodante.py log_vol`, `exp_fgarch.py mco|qml`).

## Configuración

- Curvas diarias (UTC), **frecuencia 1 h, G = 24**. Motivo: `log_vol` con 12 retornos de 5 min por
  intervalo (con 30 min serían 6: la varianza realizada sale mucho más ruidosa); operadores G×G de
  KO/CCA pequeños; T_ent = 1827 ≫ G.
- Partición fija: entrenamiento 2020-01-01..2024-12-31 (1827 días), prueba 2025-01-01..2026-08-31
  (608 días). Media, FPCA, Ψ e hiperparámetros sólo con entrenamiento (validación hacia adelante,
  último 20 %, h_val = 1). Un único ajuste; nada se reestima en la prueba.
- `log_vol`: 34 intervalos sin velas caen al piso 0.5·log(1e-12) = −13.8; se interpolan en τ dentro
  del día (preprocesamiento declarado).
- Modelos: `Bosq_pred` (FAR1Bosq, criterio predicción), `Bosq_var95` (varianza 0.95), `FARp`
  (`corrida.ajustar_far`, p ≤ 3, varianza ∈ {.90,.95,.99}), `FARp_1_7` (rezagos {1, 7}, d por
  predicción), `KO` (k ≤ 5, α ∈ {1e-3..1}), `CCA` (k ≤ 5, suavidad por defecto). Referencias:
  persistencia, media de entrenamiento, cero (log_apertura y retorno). h = 1 y 5, iterado y directo.
- Bandas: cuantiles de residuos de entrenamiento (contrato `ModeloFAR.intervalos`); para las
  referencias, lo mismo con sus residuos de entrenamiento.

## Resultados (banda puntual, prueba)

**log_vol** (la única curva con estructura predecible):

| modelo | h | modo | RMSE_F | rel. persist. | MAE_F | Winkler | PICP |
|---|---|---|---|---|---|---|---|
| Bosq_pred (p=7) | 1 | it | 0.499 | 0.747 | 0.387 | 2.50 | 0.942 |
| Bosq_var95 (p=18) | 1 | it | 0.498 | 0.746 | 0.386 | 2.50 | 0.942 |
| FARp (p=3, d=14) | 1 | it | 0.494 | 0.740 | 0.382 | 2.49 | 0.940 |
| **FARp_1_7 (d=7)** | 1 | it | **0.469** | **0.702** | **0.365** | **2.33** | 0.949 |
| KO (k=3) | 1 | it | 0.491 | 0.735 | 0.380 | 2.45 | 0.945 |
| CCA (k=3) | 1 | it | 0.490 | 0.735 | 0.380 | 2.45 | 0.945 |
| persistencia | 1 | – | 0.667 | 1 | 0.516 | 3.33 | 0.940 |
| media | 1 | – | 0.671 | 1.005 | 0.531 | 3.26 | 0.951 |
| Bosq_pred | 5 | it / dir | 0.612 / 0.604 | 0.78 / 0.77 | | 3.08 / 3.06 | |
| **FARp** | 5 | dir | **0.527** | **0.672** | 0.409 | **2.67** | 0.946 |
| FARp_1_7 | 5 | it / dir | 0.550 / 0.594 | 0.70 / 0.76 | | 2.78 / 3.01 | |
| KO / CCA | 5 | dir | 0.601 / 0.603 | 0.77 | | 3.05 | |
| persistencia / media | 5 | – | 0.785 / 0.671 | 1 / 0.85 | | 3.84 / 3.26 | |

Rodante (ventana 730, reajuste diario, hiperparámetros fijos): FARp_1_7 0.461 (h=1) y 0.528 (h=5);
Bosq/KO/CCA ≈ 0.484–0.490 (h=1), ≈ 0.593 (h=5); media móvil 0.598. Mejora pequeña sobre el ajuste
único (`metricas_rodante_log_vol.csv`).

**log_apertura** y **retorno**: todos los FAR empatan con la curva cero/media (RMSE_F 0.0159 y
0.0048; diferencias < 1 %); ninguno las supera. La "persistencia" pierde por ~30 % (no es una
referencia sensata para curvas que empiezan en 0). Ψ̂ con radio espectral 0.04–0.16: esencialmente
nula. Coherente con incrementos impredecibles.

**retorno, FAR + varianza** (media FAR Bosq p=1, B-splines; QML M=8, MCO M=6):

| varianza | PICP | MPIW | Winkler | QLIKE |
|---|---|---|---|---|
| homocedástica | 0.981 | 0.0271 | 0.0317 | −9.50 |
| EWMA 0.94 | 0.951 | 0.0197 | 0.0281 | −9.80 |
| escalar (QML) | 0.960 | 0.0197 | 0.0271 | −9.84 |
| FGARCH MCO | 0.963 | 0.0206 | 0.0273 | −9.80 |
| **FGARCH QML** | 0.955 | **0.0188** | **0.0267** | **−9.90** |

## Hallazgos

1. Sólo `log_vol` es predecible: todos los FAR bajan ~25–30 % el RMSE de la persistencia y de la
   media. KO y CCA (rango 3) ganan levemente a Bosq (p=7 o 18): mismo error con muchos menos
   factores.
2. La estructura dominante que falta es **semanal**: la ACF de los residuos tiene picos en 7, 14, 21,
   28; el residuo medio por día es −0.51 el sábado y +0.20 el lunes. `FARp_1_7` la recoge en parte
   y es el mejor a h=1; un efecto día de la semana determinista (o rezago 7 en KO/CCA) es el paso
   obvio siguiente.
3. h=5: el directo gana al iterado en FAR(1) (Bosq, KO, CCA ~1–2 %) y, sobre todo, en FARp con 3
   rezagos (0.590 → 0.527); en FARp_1_7 el iterado es mejor. La memoria larga de la volatilidad
   favorece el directo o más rezagos.
4. Núcleos de log_vol: casi toda la masa en s ≈ 0.9–1 (las últimas horas de hoy predicen todo
   mañana); el núcleo del rezago 7 de FARp_1_7 se concentra en s ≈ 0.55–0.65 y τ ≥ 0.5 (coincide con la apertura de EE. UU., 13:30 UTC).
5. Bandas: en log_apertura/retorno la prueba (2025–26) es más tranquila que el entrenamiento
   (2020–22): PICP puntual 0.98 con nominal 0.95. En log_vol la cobertura puntual es buena
   (0.94–0.95) pero la simultánea con banda puntual es baja (0.43–0.60), como debe ser; la banda
   simultánea da 0.96–0.98.
6. FGARCH: QML > MCO > escalar ≈ EWMA > homocedástica en QLIKE y Winkler; MCO deja autocorrelación
   en ε² de prueba (LB p = 0.024; QML p = 0.011, ambas en el límite). Lyapunov "producto" < 0 pero
   "hs" > 0 (0.41 MCO, 0.65 QML): la condición HS es conservadora.

## Rarezas / bugs

- `pipelines/rodante.py:71` llama `m.varianza_explicada()`, que no está en el contrato
  (`proporcion_explicada`) ni en `FARGrilla`/`FARCanonico`: `pronostico_rodante` con una fábrica de
  CCA lanza AttributeError (aquí se esquivó con una subclase).
- `datos/binance.py` (curva `log_vol`): un intervalo sin velas queda en 0.5·log(1e-12) = −13.8
  (34 puntos, valores ~10 desviaciones bajo la media) y sólo se marca el día en `incompleto`; sin
  limpiar, contamina la FPCA y las métricas L∞.
- CLAUDE.md dice 2.433 días / 700.818 filas; `leer_velas` da 2.435 días (701.280 filas tras
  reindexar, 462 velas faltantes).

## Gemelas escalares (`gemelas_*`, script `exp_gemelas.py <curva>`)

Misma partición, grilla y bandas. T1 "nivel": AR(p) sobre y_t = ∫X_t dτ (p ∈ 1..7 o {1,7}, validación
hacia adelante, h_val = 1; elegido p = 7), curva = μ + (ŷ − ȳ), iterado. T2 "última hora": MCO por τ
sobre z_t = X_t(τ_G) y z_{t−6} (el rezago 7 entró en validación), directa por h. T3: AR {1,7} por cada
τ_g. Diebold–Mariano: pérdida ‖e_t‖² con `pesos_normalizados`, HAC Bartlett con h−1 rezagos, HLN,
t_{n−1}, n = 608.

**log_vol, RMSE_F (relativo a persistencia)**

| modelo | h=1 | h=5 |
|---|---|---|
| mejor FAR (h=1 FARp_1_7; h=5 FARp p=3 directo) | **0.469 (0.702)** | **0.527 (0.672)** |
| Bosq_pred (h=5: iterado / directo) | 0.499 (0.747) | 0.612 / 0.604 |
| T1 nivel | 0.504 (0.755) | 0.560 (0.714) |
| T2 última hora | 0.504 (0.755) | 0.608 (0.775) |
| T3 AR por hora | 0.529 (0.793) | 0.569 (0.725) |
| media | 0.671 (1.005) | 0.671 (0.854) |

**DM (pérdida FAR − gemela; < 0 = FAR mejor)**

| h | FAR | rival | DM-HLN | p | dif. media rel. |
|---|---|---|---|---|---|
| 1 | FARp_1_7 | T1 | −10.1 | <1e-20 | −13.4 % |
| 1 | FARp_1_7 | T2 | −5.9 | 6e-9 | −13.5 % |
| 1 | FARp_1_7 | T3 | −12.6 | <1e-30 | −21.5 % |
| 1 | Bosq_pred | T1 / T2 | −1.25 / −0.74 | 0.21 / 0.46 | −1.9 % / −2.1 % |
| 1 | Bosq_pred | T3 | −6.5 | 2e-10 | −11.1 % |
| 5 | FARp_dir | T1 / T2 / T3 | −8.0 / −7.2 / −5.1 | <1e-6 | −11.4 / −24.8 / −14.1 % |
| 5 | Bosq_pred_dir | T1 / T3 | +5.1 / +5.0 | <1e-6 | +16.1 / +12.6 % (pierde) |
| 5 | Bosq_pred_dir | T2 | −0.72 | 0.47 | −1.5 % |

**log_apertura (control, sólo T1)**: FAR y T1 empatan con la media (RMSE_F 0.0159–0.0160);
DM FAR − T1 no significativo (h=1 p = 0.46; h=5 p = 0.09, con el FAR ligeramente peor).

**Lectura.** La estructura funcional gana algo significativo sólo cuando el FAR lleva rezagos: el
FAR(1) de Bosq no se distingue de T1 ni de T2 a h=1 (≈ 2 %, p > 0.2) y a h=5 pierde contra T1 y T3,
que traen 7 rezagos. FARp_1_7 / FARp(3) sí ganan a todas las gemelas un 11–25 % (p < 1e-6), incluso a
T1 con p = 7, que tiene la misma información semanal pero en escalar: lo que aporta lo funcional es
combinar la forma intradía con los rezagos. T3 (24 AR sin estructura) es la peor a h=1. Salvedad: el
"mejor FAR" se eligió mirando la prueba del experimento anterior (sesgo de selección); el FAR elegido
sólo con entrenamiento (Bosq_pred) no supera significativamente a T1/T2. Con 12 contrastes, los
p < 1e-6 sobreviven a Bonferroni.
