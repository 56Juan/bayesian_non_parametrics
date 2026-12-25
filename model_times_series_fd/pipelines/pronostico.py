"""Pronosticos alineados por dia objetivo.

Convencion: X (n, G) es la serie completa en orden temporal; la prueba son las filas
i_ini..n-1. El pronostico del dia j a horizonte h usa solo las filas < j - h + 1,
es decir, el origen es j - h.

Funciones
---------
- `alinear(n, i_ini, h, ...)`: calcula el bloque de historia que da un pronóstico por día de
  prueba.
- `pronostico_modelo(modelo, X, i_ini, ...)`: pronostica los días de prueba con un modelo ya
  ajustado, con o sin banda.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["alinear", "pronostico_modelo"]


def alinear(n: int, i_ini: int, h: int, m: int = 1) -> slice:
    """Bloque de historia que, pasado a `predecir`, da un pronóstico por día de prueba.

    Parámetros
    ----------
    n : int
        Número total de curvas.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    h : int
        Horizonte del pronóstico, en pasos (días).
    m : int, por defecto 1
        Rezago máximo del modelo.

    Devuelve
    --------
    slice
        Filas i_ini - h - m + 1 .. n - h - 1.

    Restricciones
    -------------
    - ValueError si no hay historia suficiente antes de la prueba para ese h y m.
    """
    ini = i_ini - h - m + 1
    if ini < 0:
        raise ValueError("No hay historia suficiente antes de la prueba para este h y m.")
    return slice(ini, n - h)


def pronostico_modelo(modelo, X, i_ini: int, h: int = 1, nivel: float | None = None,
                      tipo: str = "puntual", residuos=None, calibracion: str = "entrenamiento",
                      exogenas=None):
    """Pronóstico de los días de prueba con un modelo ya ajustado, con o sin banda.

    El pronóstico del día j a horizonte h usa sólo las filas hasta j - h.

    Parámetros
    ----------
    modelo : ModeloFAR
        Modelo ajustado con las filas < i_ini.
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    h : int, por defecto 1
        Horizonte del pronóstico, en pasos (días).
    nivel : float o None, por defecto None
        Cobertura nominal de la banda; None pronostica sin banda.
    tipo : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    residuos : array-like (n_e, G) o None, por defecto None
        Errores ya calculados para calibrar; None los calcula según `calibracion`.
    calibracion : {"entrenamiento", "validacion"}, por defecto 'entrenamiento'
        Errores con que se calibra la banda (ver `ModeloFAR.intervalos`).
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Exógenas de los mismos días que X; sólo las usan los modelos ajustados con ellas.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray o None, np.ndarray o None]
        (pred, li, ls), cada uno (n - i_ini, G); li y ls son None si nivel es None.

    Restricciones
    -------------
    - El modelo debe estar ajustado sólo con las filas < i_ini; no se puede comprobar aquí.
    - ValueError si falta historia; RuntimeError si las filas no calzan con los días de prueba.
    """
    X = np.asarray(X, dtype=float)
    s = alinear(X.shape[0], i_ini, h, getattr(modelo, "m", 1))
    exo = {}
    if exogenas is not None and getattr(modelo, "coef_exogenas_", None) is not None:
        Z = exogenas.iloc if isinstance(exogenas, pd.DataFrame) else np.asarray(exogenas)
        exo["exogenas"] = Z[s.start:s.stop + h]
        if len(exogenas) != X.shape[0]:
            raise ValueError("exogenas debe tener una fila por curva de X.")
    if nivel is None:
        pred = modelo.predecir(X[s], h, **exo)
        li = ls = None
    else:
        pred, li, ls = modelo.intervalos(X[s], h, nivel, tipo, residuos, calibracion, **exo)
    if pred.shape[0] != X.shape[0] - i_ini:
        raise RuntimeError("Desalineacion entre pronosticos y dias de prueba.")
    return pred, li, ls
