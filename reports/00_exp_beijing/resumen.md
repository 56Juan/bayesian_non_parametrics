# 00 — Experimentos exploratorios, Beijing PRSA PM2.5

Curva: log PM2.5 horario promediado sobre las 12 estaciones, un día por curva (G = 24, `curvas_beijing`).
1461 días (2013-03-01 a 2017-02-28). Entrenamiento: 1096 días hasta 2016-02-29. Prueba: 365 días desde 2016-03-01.
Los modelos se ajustan una sola vez con el entrenamiento. Los hiperparámetros se eligen por validación
hacia adelante dentro del entrenamiento (`frac_val=0.2`, `pliegues=3`, h = 1). Las bandas son al 95 %, con
cuantiles de los residuos de entrenamiento. Métricas: `fit.metricas.evaluar` en escala log.
Scripts (fuera del repo): `scratchpad/beijing/e01..e05_*.py`.

**Datos.** Faltan en promedio un 2,1 % de las horas por estación. En 81 horas no hay ninguna estación y
se interpolan (la racha más larga es de 15 h). Eso deja 29 días incompletos, 13 de ellos en prueba, con
un máximo de 11 h interpoladas en un día (`dias_incompletos.csv`). Se mantienen en el análisis.
La FPCA de entrenamiento explica 78 % con 1 componente, 92 % con 2, 96 % con 3 y 99 % con 7.

## Métricas en prueba, promedio de estaciones (banda puntual)

| modelo | hiper | h=1 RMSE_F | h=1 MAE_F | h=1 PICP | h=1 Winkler | h=3 RMSE_F (iter / dir) |
|---|---|---|---|---|---|---|
| KO | k=1, α=0 | **0.760** | 0.556 | 0.943 | 3.45 | 1.043 / 1.066 |
| CCA | k=4, suav=1e-4 | 0.761 | **0.555** | 0.944 | **3.44** | **1.042** / 1.059 |
| Bosq predicción | p=20 | 0.764 | 0.559 | 0.939 | 3.47 | 1.043 / 1.064 |
| FAR(2) predicción | d=13 | 0.767 | 0.565 | 0.939 | 3.49 | 1.048 / 1.076 |
| FAR{1,7} predicción | d=13 | 0.773 | 0.571 | 0.939 | 3.52 | 1.055 / 1.063 |
| Bosq varianza 99 % | p=7 | 0.776 | 0.579 | 0.943 | 3.50 | 1.042 / 1.051 |
| Bosq varianza 95 % | p=3 | 0.799 | 0.611 | 0.951 | 3.53 | 1.044 / 1.047 |
| Bosq varianza 90 % | p=2 | 0.838 | 0.655 | 0.951 | 3.68 | 1.045 / 1.048 |
| media de entrenamiento | – | 1.046 | 0.868 | 0.951 | 4.09 | 1.046 |
| persistencia (día anterior) | – | 1.178 | 0.897 | 0.945 | 5.67 | 1.444 |
| última hora (plana en X_t(23 h)) | – | 0.867 | 0.564 | 0.951 | 4.16 | 1.426 |
| media móvil 30 d | – | 1.063 | 0.881 | 0.942 | 4.36 | 1.078 |

Tablas completas: `metricas_prueba.csv` (incluye banda simultánea y FAR(1,2,7) y FARp elegido por
`seleccionar_far_p`, que da p=2 con varianza 99 %), `hiperparametros.json` (errores de validación) y
`metricas_prueba_Dongsi.csv` (contraste con la estación Dongsi).

## Hallazgos

1. **A h=1 todos los FAR vencen con holgura a la persistencia y a la media.** El RMSE_F baja un 27 %
   frente a la media y un 35 % frente a la persistencia. KO, CCA y Bosq por predicción quedan
   prácticamente empatados (0,760 a 0,764). El criterio por varianza al 90 o 95 % se queda corto
   (p = 2 o 3, entre 5 y 10 % peor). La validación por predicción pide muchas componentes: p = 20 de 24.
   La curva de validación baja sin parar, así que con G = 24 truncar no aporta.
2. **Casi toda la información está en las últimas horas del día anterior.** Los núcleos ψ(τ, s)
   (`05_nucleos_psi.png`) tienen toda su masa en s ≈ 23 h, y KO elige un solo factor (k = 1). La
   referencia trivial "última hora" ya alcanza el MAE_F de los FAR (0,564 contra 0,556), aunque pierde en
   RMSE_F y en L∞. El FAR aporta sobre todo el regreso a la media a lo largo del día
   (`07_error_por_tau.png`: el RMSE de KO sube de 0,18 a la hora 0 a 0,92 a las 21 h, cerca del 1,00 de
   la media; la "última hora" lo iguala hasta las 3 h y después se degrada hasta 1,13).
   La persistencia del día completo es peor que la media.
3. **Sin predictibilidad a h=3.** Todos los FAR dan RMSE_F ≈ 1,042 a 1,06, contra 1,046 de la media.
   El modo directo es sistemáticamente peor que el iterado (entre +0,005 y +0,03).
4. **p>1 y el rezago 7 no ayudan.** FAR(2) ≈ FAR(1). Con {1, 7} o {1, 2, 7} el resultado empeora un poco
   (no hay ciclo semanal aprovechable) y el radio espectral sube a ~0,8. El núcleo del rezago 7 es ruido
   en franjas.
5. **Estacionalidad.** El error absoluto es máximo en invierno (RMSE_F de KO 1,00 en diciembre y 0,92 en
   enero, frente a 0,52 en junio; `08_error_por_mes.png`). Frente a la media, la ganancia es mayor
   en septiembre, octubre, febrero y marzo (cociente de 0,62 a 0,66) y mínima en mayo y julio (0,87 a 0,92).
   El residuo tiene un sesgo mensual de hasta ±0,2 por la media constante del FAR
   (`11_sesgo_residuo_por_mes.png`). Su dispersión es mayor en diciembre y enero.
   Reajustar en ventana rodante no ayuda: con 730 o 365 días el resultado es ≈ igual al ajuste único
   (KO 0,768 y 0,771) y con 90 días empeora (0,80 a 0,84; `metricas_rodante.csv`).
6. **Bloque B.** Las bandas puntuales tienen un PICP de 0,94 (algo bajo el 95 % nominal, porque usan
   residuos dentro de muestra) y un PICP simultáneo de solo ≈ 0,75. Con `tipo="simultaneo"`, la cobertura
   simultánea sube a 0,93 a 0,96, pero el MPIW pasa de 2,8 a 4,7. El Winkler de los FAR (3,44) es mucho
   mejor que el de la media (4,09) y el de la persistencia (5,67).
7. **Heterocedasticidad (FAR + FGARCH).** Los residuos del FAR muestran volatilidad estacional
   (`12_fgarch_volatilidad.png`): en invierno la σ es alta y en la tarde-noche más todavía. La ACF de
   ‖ε‖ y ‖ε‖² es pequeña pero positiva a muchos rezagos (`10_acf_normas_residuos.png`), es decir,
   varianza que cambia lento, no agrupamiento de corto plazo (Ljung-Box de ē² en entrenamiento: p = 0,014).
   El FGARCH con B-splines (M = 4) mejora poco el QLIKE (0,278 contra 0,297 homocedástico) y el Winkler
   (3,45 contra 3,52 con media Bosq, 3,39 contra 3,44 con media KO). El EWMA 0,94 es peor que la varianza
   constante. El FGARCH con base Fourier (M = 3) no converge, tiene un exponente de Lyapunov > 0 y valores
   en el piso, y su QLIKE explota (6,6e4).
8. **Estación Dongsi.** El ranking es el mismo (KO 0,872, CCA 0,873, Bosq por predicción 0,879, contra
   1,106 de la media y 1,287 de la persistencia), con más ruido. A h=3 tampoco hay ganancia sobre la media.

## Rarezas y bugs (código no modificado)

- `pipelines/rodante.py:71` llama a `m.varianza_explicada()`, que `FARCanonico`
  (`models/far/far_cca/canonico.py`) no define. Por eso `pronostico_rodante(..., fabrica=lambda:
  FARCanonico(...))` lanza AttributeError. Debería usar `proporcion_explicada()`, que es el contrato.
- `pipelines/far_fgarch.py:44` y `pipelines/fgarch.py`: el valor por defecto `candidatos=(4, 6, 8)` no
  sirve con `base="fourier"` (Fourier exige K impar), y falla con "Ningun M ... es ajustable".
- Con FGARCH Fourier en estos datos, el Ljung-Box de ε² da p = 1,0 exacto. Es un artefacto: unos pocos
  ε enormes por el piso de σ².
- Los selectores quedan en el borde de la grilla: Bosq por predicción elige el máximo de componentes
  (10 con el tope por defecto, 20 al subirlo), KO elige α = 0 y la CCA, la suavidad más baja con
  penalización > 0. Con G = 24, la regularización no aporta.
- La referencia `cero` de `pipelines.pronostico.referencias` no tiene sentido en escala log (RMSE ≈ 4) y
  no se reporta.

## Figuras

01 curvas al azar y media ± de por estación del año · 02 heatmap días × horas (con días interpolados)
· 03 media diaria y su ACF · 04 autofunciones FPCA y varianza acumulada · 05 núcleos ψ(τ, s) ·
06 pronóstico contra observado con banda, 8 días de prueba · 07 RMSE por hora, h = 1 y 3 ·
08 RMSE_F por mes y cociente contra la media · 09 barras de métricas · 10 ACF de normas de residuos ·
11 sesgo del residuo por mes · 12 varianza condicional FGARCH/EWMA y σ(τ) por estación.

## Gemelas escalares contra el mejor FAR (`gemelas_*`, script e06)

Se usan la misma partición, la misma grilla y las mismas bandas (cuantiles de los residuos de
entrenamiento a h, puntuales y simultáneas). Los rezagos se eligen por validación hacia adelante en el
entrenamiento (frac_val 0.2, 3 pliegues, h=1; `gemelas_seleccion_validacion.csv`).

- **T1 nivel**: AR sobre y_t = ∫X_t. La validación elige rezagos {1, 2}. La curva se arma como
  μ(τ) + (ŷ − ȳ), iterada.
- **T2 última hora**: MCO por τ sobre z_t = X_t(23 h), directo por h. La validación elige solo el
  rezago 1; el rezago 7 no aporta.
- **T3 AR por hora**: 24 modelos AR(1) independientes, uno por hora, más la variante con rezagos {1, 7}.

| modelo | h=1 RMSE_F | h=1 MAE_F | h=1 Winkler | h=3 RMSE_F | h=3 Winkler |
|---|---|---|---|---|---|
| KO | 0.760 | 0.556 | 3.45 | 1.043 | 4.04 |
| CCA | 0.761 | 0.555 | 3.44 | 1.042 | 4.05 |
| Bosq_pred | 0.764 | 0.559 | 3.47 | 1.043 | 4.09 |
| T2 última hora | **0.760** | 0.556 | **3.43** | 1.045 | 4.08 |
| T1 nivel | 0.921 | 0.745 | 3.98 | 1.047 | 4.13 |
| T3 AR por hora | 0.974 | 0.799 | 4.00 | 1.045 | 4.08 |
| media | 1.046 | 0.868 | 4.09 | 1.046 | 4.09 |

Diebold–Mariano de KO contra cada rival. La pérdida es ‖e_t‖²_{L²}; el estadístico usa la varianza HAC
de Newey–West con h−1 rezagos y la corrección HLN (`gemelas_dm.csv`). Una diferencia relativa negativa
significa que KO tiene menos pérdida.

| h | rival | dif. relativa | DM-HLN | p |
|---|---|---|---|---|
| 1 | T1 nivel | −31.9 % | −7.46 | <0.001 |
| 1 | T2 última hora | −0.06 % | −0.06 | 0.95 |
| 1 | T3 AR por hora | −39.2 % | −9.33 | <0.001 |
| 1 | CCA / Bosq_pred | −0.3 % / −1.1 % | −0.49 / −1.69 | 0.63 / 0.09 |
| 3 | T1 / T2 / T3 / media | −0.3 % a −0.7 % | −0.64 a −0.78 | 0.43 a 0.55 |

**¿Gana algo significativo la estructura funcional sobre la gemela escalar? No.**

- **A h=1, frente a la gemela correcta, no hay diferencia.** La gemela "última hora" (T2) reproduce al
  FAR: tiene el mismo RMSE_F y MAE_F, un Winkler apenas menor y DM con p = 0.95. Esto concuerda con el
  núcleo de KO, de rango 1 y concentrado en s = 23 h. Todo lo que predice el FAR es la regresión de la
  curva de mañana sobre el último valor de hoy.
- **El FAR sí supera con fuerza a las gemelas mal elegidas.** Gana a T1 (nivel diario), que pierde la
  información de la hora 23 al promediar, y a T3 (AR por hora), que usa la misma hora del día anterior y
  no la última.
- **A h=3 nadie le gana a la media.** Ninguna diferencia es significativa.
- **Bloque B:** las bandas son prácticamente idénticas entre KO y T2.

En Beijing, por lo tanto, la ventaja del enfoque funcional consiste en elegir solo la covariable correcta
(el final del día anterior). Para el pronóstico puntual no aporta estructura adicional.

Figuras: `gemelas_metricas.png` (RMSE_F, MAE_F y Winkler relativos a la media, h = 1 y 3),
`gemelas_error_por_tau.png` (RMSE por hora, FAR contra T1, T2 y T3) y `gemelas_dm.png` (pérdida
acumulada KO − gemela en la prueba).
