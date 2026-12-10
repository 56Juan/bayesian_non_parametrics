# 00_bases — pipeline R y módulos Python: comparación

Fecha: 2026-12-09. Grilla completa (imputados como datos), τ_g = g/G, pesos trapezoidales
normalizados, entrenamiento = primeras round(0.8·T) filas. K por GCV en entrenamiento.
La FPCA quedó fuera del estudio como base (decisión del autor, 2026-12-09).

## Qué hay

| Pieza | Ruta | Estado |
|---|---|---|
| Pipeline R | `R/bases/*.R`, `notebooks/00_bases.R` | corre completo (~3 min), 3 series × 13 variantes |
| Bases y coeficientes | `data/functional/` | phi, coef, gram, meta de las 39 configuraciones elegidas (`config.json` en `artefact/reales/00_bases/`) |
| Módulos Python | `bases/splinets` (`BaseSplinet`), `bases/wavelets` (`BaseWavelet`), `bases/tramos` (`BaseTramos`) | subclases de `Suavizador`; 272 tests en verde |
| Comparación | `notebooks/00_bases_comparar.py` → `comparacion_R_python.csv`, `comparacion_errores_R_python.csv` | corrida |
| Documentación de los paquetes | `documentacion_paquetes.md` | receta de réplica de Splinets y wavelets |

## Diferencia máxima R vs Python (sobre las tres series)

| base | variante | Φ | coef (rel.) | Gram | L2 prueba |
|---|---|---|---|---|---|
| splinet | spnt / gsob / twob, no periódica y periódica | ≤ 7e-14 | ≤ 8e-14 | ≤ 1e-14 | ≤ 4e-13 |
| wavelet | haar, d4 | ≤ 1e-14 | ≤ 4e-15 | ≤ 6e-15 | ≤ 4e-13 |
| wavelet | la8 | 3e-11 | 1e-12 | 2e-12 | 2e-10 |
| wavelet | c6 | 8e-6 | 1e-6 | 2e-6 | 1e-4 (sobre 92 MWh) |
| tramos | bloques | 4e-15 | 4e-15 | 3e-16 | 3e-13 |
| bspline / fourier | — | ≤ 4e-14 | ≤ 4e-13 | ≤ 3e-13 | ≤ 2e-12 |

En las 642 filas de errores (todas las K), la diferencia relativa máxima es 2e-8 (c6); sin c6,
≤ 3e-14. El K elegido coincide en todas las bases, variantes y series. La diferencia de c6 viene
de un coeficiente mal redondeado en el filtro del paquete R (no es exactamente ortogonal);
Python usa el filtro exacto de PyWavelets.

## Ajustes hechos para que coincidan

1. **Borde de splinets no periódicas.** El espacio de Splinets se anula (con derivadas) en los
   nudos extremos; con nudos en [τ_1, τ_G] la reconstrucción falla en los bordes (Beijing, K = 12:
   L2 de prueba 14.9 contra 2.27). Se extiende la red 3 intervalos a cada lado (`borde="extendido"`,
   por defecto; `"cero"` conserva la red original). Consecuencia: en la grilla es el mismo espacio
   que `BaseBSpline` con el mismo K, y la base es ortonormal en el intervalo extendido, no en la grilla.
2. **Escala de wavelets:** Φ = √(G−1)·Tᵀ en ambos lados (Gram exactamente I salvo dos
   direcciones de borde por las medias celdas del trapecio).

## Resultados (L2 de prueba, K elegido)

| base | btc | beijing | electricidad |
|---|---|---|---|
| splinet no periódica (= bspline) | 0.503 (60) | 2.27 (12) | 44.6 (17) |
| splinet periódica | 0.527 (48) | 3.00 (11) | 42.5 (17) |
| wavelet la8 (mejor wavelet) | 0.481 (72) | 2.73 (12) | 75.1 (12) |
| tramos | 0.535 (48) | 3.04 (12) | 176.4 (12) |
| fourier | 0.518 (51) | 2.96 (11) | 51.4 (15) |

Lectura:
- Las tres variantes de splinets (spnt, gsob, twob) generan el mismo espacio: dan el mismo error.
  Difieren en los coeficientes y su localidad, que es lo que hereda el FAR.
- En electricidad, la truncación por niveles de wavelets en G = 24 sólo admite K ∈ {3, 6, 12, 24}
  y queda lejos de splines y Fourier.

## Localidad (fracción del dominio que concentra el 95 % de ‖φ‖², media por función)

| base | btc | beijing | electricidad |
|---|---|---|---|
| tramos | 0.02 | 0.08 | 0.08 |
| bspline | 0.03 | 0.16 | 0.11 |
| splinet spnt / twob / gsob (no periódica) | 0.04 | 0.24 / 0.19 / 0.22 | 0.16 / 0.14 / 0.15 |
| wavelet haar / d4–c6 | 0.05 / ~0.07 | 0.25 / ~0.31 | 0.25 / ~0.31 |
| fourier | 0.69 | 0.75 | 0.70 |

## Advertencias

- `gsob` periódica no es ortonormal (el paquete R usa la Gram en banda y omite el cruce de las
  funciones que dan la vuelta); Python lo replica tal cual. Evitarla.
- Splinets periódicas fallan en el paquete con menos de 7 intervalos (esos K se omiten).
- Con splinets no periódicas y wavelets, ΦᵀWΦ ≠ I en la grilla: usar `gram_` (el ajuste por MCO ya
  lo hace).

## Conclusión

Los módulos Python reproducen el pipeline R a precisión de máquina (c6 a 1e-6) en Φ, coeficientes,
Gram, errores y elección de K. Sirven para alimentar el FAR dentro del paquete, con el mismo
`Dominio`. R queda como referencia de validación (`tests/datos_r/` y `00_bases_comparar.py`).
