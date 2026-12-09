"""Pronosticos alineados por dia objetivo.

Convencion: X (n, G) es la serie completa en orden temporal; la prueba son las filas
i_ini..n-1. El pronostico del dia j a horizonte h usa solo las filas < j - h + 1,
es decir, el origen es j - h.
"""

from __future__ import annotations

import numpy as np

__all__ = ["alinear", "pronostico_modelo"]


def alinear(n: int, i_ini: int, h: int, m: int = 1) -> slice:
    """Bloque de historia que, pasado a `predecir`, da un pronostico por dia de prueba."""
    ini = i_ini - h - m + 1
    if ini < 0:
        raise ValueError("No hay historia suficiente antes de la prueba para este h y m.")
    return slice(ini, n - h)


def pronostico_modelo(modelo, X, i_ini: int, h: int = 1, modo: str = "iterado",
                      nivel: float | None = None, tipo: str = "puntual", residuos=None):
    """(pred, li, ls) para los dias i_ini..n-1; li, ls son None si nivel es None."""
    X = np.asarray(X, dtype=float)
    s = alinear(X.shape[0], i_ini, h, getattr(modelo, "m", 1))
    if nivel is None:
        pred = modelo.predecir(X[s], h, modo)
        li = ls = None
    else:
        pred, li, ls = modelo.intervalos(X[s], h, modo, nivel, tipo, residuos)
    if pred.shape[0] != X.shape[0] - i_ini:
        raise RuntimeError("Desalineacion entre pronosticos y dias de prueba.")
    return pred, li, ls
