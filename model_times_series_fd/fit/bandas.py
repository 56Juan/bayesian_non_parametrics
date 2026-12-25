"""Límites de una banda de predicción a partir de errores, comunes al FAR y al FGARCH.

Funciones
---------
- `limites_banda(E, ...)`: calcula los límites inferior y superior que se suman al pronóstico.
"""

from __future__ import annotations

import numpy as np

__all__ = ["TIPOS_BANDA", "limites_banda"]

TIPOS_BANDA = ("puntual", "simultaneo")


def limites_banda(E, nivel: float = 0.95, tipo: str = "puntual",
                  fuera_de_muestra: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Límites de la banda, como cuantiles empíricos de los errores.

    tipo="puntual": cuantiles por τ (cobertura por punto). tipo="simultaneo": m(τ) ± c s(τ), con m
    y s la media y la desviación de E y c el cuantil `nivel` de max_τ |e - m| / s (cobertura de la
    curva entera).

    Parámetros
    ----------
    E : np.ndarray (n, G)
        Errores con que se calibra, una curva por fila.
    nivel : float, por defecto 0.95
        Cobertura nominal, en (0, 1).
    tipo : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    fuera_de_muestra : bool, por defecto False
        True si E son errores fuera de muestra: usa el cuantil de posición p (n + 1), que con
        errores intercambiables da la cobertura nominal también con pocos errores.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (lo, hi), cada uno (G,).

    Restricciones
    -------------
    - `nivel` en (0, 1) y `tipo` válido (ValueError).
    - Con menos de 2 / (1 - nivel) - 1 errores (39 al 95 %) los cuantiles puntuales extremos son el
      mínimo y el máximo, y la banda queda corta.
    """
    if not 0 < nivel < 1:
        raise ValueError("nivel debe estar en (0, 1).")
    metodo = "weibull" if fuera_de_muestra else "linear"
    a = 1.0 - nivel
    if tipo == "puntual":
        lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0, method=metodo)
    elif tipo == "simultaneo":
        m = E.mean(axis=0)
        s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
        c = np.quantile(np.max(np.abs(E - m) / s, axis=1), nivel, method=metodo)
        lo, hi = m - c * s, m + c * s
    else:
        raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
    return lo, hi
