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
- `cortes_reajuste(i_ini, n, cada)`: primeras filas que cada ajuste no ve.
- `pronostico_bloque(modelo, X, corte, fin, ...)`: reajusta un modelo y pronostica hasta el reajuste
  siguiente.
- `bandas_al_dia(E0, E, cortes, h, ...)`: límites de la banda, recalibrados en cada reajuste.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fit.bandas import limites_banda

__all__ = ["alinear", "pronostico_modelo", "cortes_reajuste", "pronostico_bloque", "bandas_al_dia"]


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


def cortes_reajuste(i_ini: int, n: int, cada: int | None) -> list[int]:
    """Primera fila que no ve cada ajuste.

    Parámetros
    ----------
    i_ini : int
        Primera fila de prueba.
    n : int
        Número total de curvas.
    cada : int o None
        Días entre reajustes; None ajusta una sola vez.

    Devuelve
    --------
    list[int]
        i_ini, i_ini + cada, ...

    Restricciones
    -------------
    - cada >= 1 (ValueError).
    """
    if cada is None:
        return [i_ini]
    if cada < 1:
        raise ValueError("Los días entre reajustes deben ser >= 1.")
    return list(range(i_ini, n, int(cada)))


def pronostico_bloque(modelo, X, corte: int, fin: int, horizontes, exogenas=None) -> dict:
    """Reajusta un modelo con las filas < corte y pronostica desde los orígenes corte - 1..fin - 2.

    Los hiperparámetros quedan fijos; se reestima todo lo demás (media, FPCA, operadores y efecto de
    las exógenas).

    Parámetros
    ----------
    modelo : ModeloFAR
        Modelo sin ajustar, con sus hiperparámetros ya elegidos.
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    corte, fin : int
        Este reajuste y el siguiente.
    horizontes : iterable de int
        Horizontes del pronóstico, en días.
    exogenas : np.ndarray (T, q) o None, por defecto None
        Exógenas de los mismos días que X, si el modelo las usa.

    Devuelve
    --------
    dict[int, np.ndarray]
        {h: pronósticos de las filas corte - 1 + h .. min(fin - 1 + h, T) - 1}.

    Restricciones
    -------------
    - El último día del ajuste es el primer origen: un modelo nunca pronostica desde un día anterior
      a sus datos, tampoco con h > 1.
    """
    exo = lambda a, b: {} if exogenas is None else {"exogenas": exogenas[a:b]}
    m = modelo.ajustar(X[:corte], **exo(0, corte))
    r = {}
    for h in horizontes:
        hasta = min(fin - 1, X.shape[0] - h)                      # orígenes corte - 1 .. hasta - 1
        a = corte - m.m
        r[h] = (m.predecir(X[a:hasta], h, **exo(a, hasta + h)) if hasta >= corte
                else np.empty((0, X.shape[1])))
    return r


def bandas_al_dia(E0, E, cortes, h: int, nivel: float = 0.95, tipo: str = "puntual"):
    """Límites de la banda de cada día, recalibrados con los errores vistos hasta cada reajuste.

    Parte de los errores de validación; en cada reajuste entran los de la prueba ya observados y
    salen los más antiguos, así que el número de errores no cambia.

    Parámetros
    ----------
    E0 : np.ndarray (n_e, G)
        Errores de validación a horizonte h, en orden temporal.
    E : np.ndarray (n_p, G)
        Errores de los días de prueba a horizonte h.
    cortes : list[int]
        Los de `cortes_reajuste`; el primero es el comienzo de la prueba.
    h : int
        Horizonte.
    nivel : float, por defecto 0.95
        Cobertura nominal, en (0, 1).
    tipo : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        Lo que se suma al pronóstico de cada día: (inferior, superior), cada uno (n_p, G).

    Restricciones
    -------------
    - La banda de un día usa sólo errores de días hasta su origen.
    """
    lo, hi = np.empty_like(E), np.empty_like(E)
    for i, c in enumerate(cortes):
        visto = c - cortes[0]
        desde = 0 if i == 0 else visto - 1 + h
        lo[desde:], hi[desde:] = limites_banda(np.vstack([E0, E[:visto]])[-len(E0):], nivel, tipo,
                                               fuera_de_muestra=True)
    return lo, hi
