# 00 — Experimento exploratorio: UCI ElectricityLoadDiagrams 2011-2014

Scripts (fuera del paquete): `C:\Users\56jua\AppData\Local\Temp\claude\s\340385312121\scratchpad\electricidad\`
(`cargar.py`, `explorar.py`, `curvas.py`, `exp.py [24|96]`, `graficos.py`).

## Datos

- Clientes: los 159 con consumo no nulo antes de 2012-01-01 y hasta 2014-12-31 (de 370; 210 empiezan en 2012-2014 y 1 se apaga en 2012-09).
- Período 2012-01-01 a 2014-12-31: 1096 días. Sello UCI = fin del cuarto de hora (se resta 15 min para asignar el día).
- Cambio de hora: los 3 domingos de marzo tienen 4 cuartos en ~0 → interpolación lineal; los 3 de octubre tienen 4 cuartos con dos horas sumadas → divididos por 2. La hora queda en reloj local, 24 h todos los días. Nota: los cuartos afectados son los sellos 01:00-01:45 (no 01:15-02:00), así que el hueco cae un cuarto antes de lo esperado si el sello es el fin del intervalo.
- Curva: log de la potencia media horaria agregada (MW), G = 24, τ = centro de cada hora. Corrida secundaria con G = 96 (`*_G96.*`).
- Días anómalos (|z| > 4 del nivel frente a la mediana del mismo día ±4 semanas, `dias_anomalos.csv`): 25-dic y 1-ene de cada año (caída de ~45 %) y días de calor en julio 2013 y junio 2012. No se eliminan; `rmse_f_sin_festivos` excluye esos días y el siguiente como objetivo.
- El efecto semanal en el nivel es débil (domingo ~3 % bajo); el ciclo anual (pico de verano) domina.

## Protocolo

Entrenamiento 2012-2013 (731 días), prueba 2014 (365), un solo ajuste. Hiperparámetros con `validar_por_prediccion` (último 20 % del entrenamiento, h_val = 1). Bandas al 95 % con cuantiles de residuos de entrenamiento (las referencias usan los residuos de su propia regla). h = 1 y h = 7, iterado y directo.

Modelos: `Bosq_pred` (FAR1Bosq, criterio predicción, p ≤ 24), `Bosq_var95`, `FARp_r` (r = 1..7 y [1, 7], d por predicción), `KO`/`CCA` con rezago 1 y [1, 7], y variantes `_dsem` (curva menos la media de entrenamiento de su día de la semana). Referencias: media, persistencia X_t y semanal X_{t-6} (con h = 7, la semanal es la persistencia).

## Resultados (G = 24, banda puntual, `metricas.csv`)

| modelo | h | MAE_F | RMSE_F | RMSE_F sin festivos | L∞ medio | Winkler | PICP |
|---|---|---|---|---|---|---|---|
| FARp_1y7_dsem | 1 | 0.0289 | **0.0486** | 0.0372 | 0.0649 | **0.282** | 0.92 |
| FARp_7 (elegido en validación) | 1 | 0.0293 | 0.0506 | 0.0386 | 0.0689 | 0.302 | 0.92 |
| KO_1y7 | 1 | 0.0306 | 0.0529 | 0.0376 | 0.0680 | 0.305 | 0.92 |
| CCA_1y7 | 1 | 0.0302 | 0.0526 | 0.0374 | 0.0677 | 0.302 | 0.93 |
| FARp_1 | 1 | 0.0335 | 0.0563 | 0.0427 | 0.0783 | 0.319 | 0.93 |
| KO | 1 | 0.0326 | 0.0568 | 0.0405 | 0.0770 | 0.319 | 0.94 |
| CCA | 1 | 0.0330 | 0.0569 | 0.0409 | 0.0770 | 0.320 | 0.93 |
| Bosq_pred (p = 18) | 1 | 0.0335 | 0.0576 | 0.0417 | 0.0785 | 0.325 | 0.93 |
| Bosq_var95 (p = 3) | 1 | 0.0360 | 0.0678 | 0.0434 | 0.0862 | 0.381 | 0.95 |
| persistencia | 1 | 0.0342 | 0.0792 | 0.0399 | 0.0906 | 0.432 | 0.95 |
| semanal | 1 | 0.0447 | 0.0760 | 0.0664 | 0.0967 | 0.418 | 0.96 |
| media | 1 | 0.0859 | 0.1115 | 0.0969 | 0.1469 | 0.518 | 0.93 |
| FARp_7 iterado | 7 | 0.0432 | **0.0709** | 0.0583 | 0.0895 | 0.417 | 0.94 |
| FARp_1y7_dsem iterado | 7 | 0.0454 | 0.0717 | 0.0597 | 0.0904 | 0.412 | 0.92 |
| FARp_1 directo | 7 | 0.0454 | 0.0725 | 0.0594 | 0.0912 | 0.412 | 0.94 |
| Bosq_pred directo | 7 | 0.0469 | 0.0739 | 0.0599 | 0.0926 | 0.418 | 0.94 |
| Bosq_pred iterado | 7 | 0.0584 | 0.0867 | 0.0706 | 0.1107 | 0.459 | 0.93 |
| persistencia (= semanal) | 7 | 0.0447 | 0.0760 | 0.0664 | 0.0967 | 0.418 | 0.96 |

## Hallazgos

1. **h = 1**: los FAR con rezago 7 ganan en todas las métricas de error y en Winkler. El mejor es FAR(1, 7) sobre la curva desestacionalizada por día de semana (−39 % RMSE_F frente a la persistencia, −36 % frente a la semanal, −15 % en MAE_F). Sin festivos la ventaja sobre la persistencia baja a −7 %: casi toda la ganancia en RMSE viene de no arrastrar las caídas de Navidad y Año Nuevo.
2. **El rezago 7 sí ayuda**: el RMSE_F de validación baja de forma monótona de p = 1 (0.052) a p = 7 (0.041). En prueba, FARp_7 da 0.0506 frente a 0.0563 de FARp_1. KO y CCA mejoran ~7 % al pasar de [1] a [1, 7].
3. **Bosq, KO y CCA con un rezago quedan prácticamente empatados** (RMSE_F entre 0.0568 y 0.0576). Con rezago 1 el método de estimación de Ψ pesa menos que la estructura de rezagos.
4. **Truncamiento**: la validación elige rango casi completo (Bosq p = 18/24, KO k = 20-24, CCA k = 20-24, α y suavidad mínimos). Los topes por defecto del paquete (10 componentes, ks = (1, 2, 3)) habrían quedado en el borde. `Bosq_var95` (p = 3) es el peor FAR. Los núcleos ψ de rango completo son muy rugosos (`nucleos_psi.png`); el de Bosq_var95 es suave y legible: la noche anterior y la tarde-noche (20-24 h) predicen todo el día siguiente.
5. **h = 7**: el iterado de rezago 1 pierde contra la persistencia (0.087 vs 0.076). El directo de rezago 1 sí le gana (0.072-0.074), y FARp_7 iterado es el mejor (0.0709, −7 %; sin festivos −12 %). En MAE_F, persistencia y FAR quedan casi empatados (0.0447 vs 0.0432).
6. **Bloque B**: la banda puntual cubre ~92 % por punto (por debajo de 0.95, porque usa residuos dentro de muestra) y ~55-65 % por curva. La banda simultánea da 91-95 % por curva, con un MPIW 1.7 veces mayor.
7. **Día de la semana**: con todos los días, miércoles y jueves concentran el error, por los festivos de 2014 (1-ene miércoles, 25-dic jueves) y el día siguiente. Sin ellos el error es parejo. La persistencia es buena de martes a sábado; el domingo es el día que más gana el FAR. La semanal falla los miércoles incluso sin festivos, probablemente el 8-ene, que copia el 1-ene.
8. **Residuos (prueba, h = 1)**: el ACF de ‖ε_t‖ es 0.4-0.54 en el rezago 1, lo que muestra heterocedasticidad persistente (racimos de error: calor, festivos), y tiene un pico en el rezago 6. El error de nivel tiene un ACF de −0.15 en el rezago 1 y ~0.13 en 6-7, probablemente arrastrado por los pares 25-dic/1-ene.
9. **G = 96**: el orden de los modelos es el mismo y los errores son algo mayores (RMSE_F de FARp_7 = 0.0522). Tarda 16 s contra 1.6 s con G = 24.

## Bugs y rarezas

- `pipelines/rodante.py:71` llama a `m.varianza_explicada()`, que no existe en `FARCanonico` (sí en KO como alias y en Bosq). `pronostico_rodante(..., fabrica=lambda: FARCanonico(...))` lanza AttributeError. Debería usar `proporcion_explicada()`, que es parte del contrato.
- Topes por defecto: `far_bosq/far1.py:34` y `far_p.py:33` (10 componentes) y `ks=(1, 2, 3)` en `seleccionar_factores` (`far_ko/factores_predictivos.py:108`) y `seleccionar_canonico` (`far_cca/canonico.py:98`). En esta serie, el óptimo de validación cae fuera de esos topes.

## Gemelas escalares (`gemelas_*`)

Script `gemelas.py` (mismo scratchpad). Se usan la misma partición, G = 24 y bandas de cuantiles de residuos de entrenamiento (puntual y simultánea). Todas las gemelas se aplican a la curva cruda y a la `_dsem`. "Sin festivos" excluye 1-ene, 2-ene, 25-dic y 26-dic de 2014 (n = 361).

- **T1 nivel**: AR sobre y_t = ∫X_t, con X̂ = μ + (ŷ − ȳ). La validación elige los rezagos 1..7.
- **T2 última hora**: MCO por τ sobre z_t = X_t(τ_G), directa por h. La validación elige {1, 7}.
- **T3 AR por hora**: 24 modelos AR{1, 7} independientes, iterados.
- La persistencia y la semanal se reimplementaron con el mismo contrato.

| h | modelo | RMSE_F | sin fest. | MAE_F | sin fest. | Winkler | sin fest. |
|---|---|---|---|---|---|---|---|
| 1 | FARp_1y7_dsem | **0.0486** | **0.0372** | **0.0289** | 0.0266 | **0.282** | **0.2016** |
| 1 | FARp_7 | 0.0506 | 0.0386 | 0.0293 | 0.0268 | 0.302 | 0.217 |
| 1 | T3_dsem | 0.0628 | 0.0374 | 0.0301 | **0.0257** | 0.361 | 0.205 |
| 1 | T3 | 0.0635 | 0.0398 | 0.0319 | 0.0277 | 0.365 | 0.215 |
| 1 | T2_dsem / T2 | 0.0649 / 0.0662 | 0.047 / 0.052 | 0.039 / 0.042 | 0.035 / 0.039 | 0.36 / 0.35 | 0.23 / 0.25 |
| 1 | T1_dsem / T1 | 0.0688 / 0.0699 | 0.045 / 0.048 | 0.038 / 0.040 | 0.034 / 0.036 | 0.38 / 0.39 | 0.22 / 0.24 |
| 1 | persistencia | 0.0792 | 0.0399 | 0.0342 | 0.0280 | 0.432 | 0.2017 |
| 7 | FARp_7 iterado | **0.0709** | 0.0583 | **0.0432** | 0.0410 | 0.417 | 0.335 |
| 7 | T3_dsem | 0.0711 | **0.0561** | 0.0432 | **0.0403** | **0.393** | **0.298** |
| 7 | T3 | 0.0716 | 0.0571 | 0.0440 | 0.0412 | 0.398 | 0.306 |
| 7 | T1_dsem | 0.0750 | 0.0603 | 0.0482 | 0.0455 | 0.399 | 0.303 |
| 7 | persistencia | 0.0760 | 0.0664 | 0.0447 | 0.0431 | 0.418 | 0.357 |

En la prueba DM (`gemelas_dm.csv`, pérdida ‖e_t‖², NW con h − 1 rezagos, corrección HLN, t con n − 1 gl), un estadístico menor que 0 indica que gana el FAR:

| FAR, h | gemela | DM (p), con festivos | dif. rel. | DM (p), sin festivos | dif. rel. |
|---|---|---|---|---|---|
| FARp_1y7_dsem, 1 | T1_dsem | −2.55 (0.011) | −50 % | −5.41 (<0.001) | −33 % |
| FARp_1y7_dsem, 1 | T2_dsem | −3.27 (0.001) | −44 % | −6.80 (<0.001) | −37 % |
| FARp_1y7_dsem, 1 | T3 | −2.08 (0.038) | −42 % | −1.51 (0.13) | −13 % |
| FARp_1y7_dsem, 1 | T3_dsem | −1.89 (0.060) | −40 % | −0.17 (0.87) | −1 % |
| FARp_1y7_dsem, 1 | persistencia | −2.03 (0.044) | −62 % | −2.12 (0.035) | −13 % |
| FARp_7, 1 | T3 | −1.87 (0.063) | −36 % | −0.43 (0.66) | −6 % |
| FARp_7, 1 | persistencia | −1.98 (0.048) | −59 % | −0.70 (0.49) | −7 % |
| FARp_7, 7 | T1 | −1.70 (0.090) | −13 % | −1.26 (0.21) | −11 % |
| FARp_7, 7 | T2 | −2.28 (0.023) | −20 % | −2.12 (0.034) | −19 % |
| FARp_7, 7 | T3 | −0.30 (0.77) | −2 % | +0.51 (0.61) | +4 % |
| FARp_7, 7 | T3_dsem | −0.08 (0.94) | −1 % | +0.91 (0.36) | +8 % |
| FARp_7, 7 | persistencia | −0.89 (0.38) | −13 % | −1.21 (0.23) | −23 % |

**¿La estructura funcional gana algo significativo sobre la gemela escalar?** Sobre los resúmenes de rango bajo (T1 nivel y T2 última hora), sí y con claridad en h = 1, con p < 0.01 con y sin festivos. Sobre el AR por hora (T3), que es la gemela relevante, no. En h = 1 el FAR le gana sólo con festivos (p ≈ 0.04-0.06). La ventaja sale casi entera de 1-2 ene y 25-26 dic, como se ve en los saltos de `gemelas_dm.png`. Sin festivos, la diferencia con T3_dsem es de −1 % (p = 0.87), y T3_dsem tiene incluso menor MAE_F. En h = 7, T3 y T3_dsem empatan o superan al FAR, y sin festivos dan mejor Winkler. Lo que sí aporta es el rezago 7 y la desestacionalización, no el acoplamiento entre horas que agrega el núcleo ψ(τ, s).

PNG:
- `gemelas_metricas.png`: RMSE_F, MAE_F y Winkler relativos a la persistencia, con y sin festivos.
- `gemelas_error_por_tau.png`: RMSE por hora del FAR frente a T1, T2 y T3.
- `gemelas_dm.png`: pérdida acumulada FAR − gemela, con los festivos en rojo.
