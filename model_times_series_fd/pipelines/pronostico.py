"""Pronosticos alineados por dia objetivo y referencias simples.

Convencion: X (n, G) es la serie completa en orden temporal; la prueba son las filas
i_ini..n-1. El pronostico del dia j a horizonte h usa solo las filas < j - h + 1,
es decir, el origen es j - h.
"""

from __future__ import annotations

import numpy as np

__all__ = ["alinear", "pronostico_modelo", "referencias"]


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


def referencias(X, i_ini: int, h: int = 1, mu_ent=None) -> dict:
    """Media de entrenamiento, curva cero y persistencia (curva del origen j - h)."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0] - i_ini
    mu = X[:i_ini].mean(axis=0) if mu_ent is None else np.asarray(mu_ent)
    return {"media": np.tile(mu, (n, 1)),
            "cero": np.zeros((n, X.shape[1])),
            "persistencia": X[i_ini - h:X.shape[0] - h].copy()}
