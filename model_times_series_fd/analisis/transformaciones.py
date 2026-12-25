"""Transformaciones punto a punto de la serie cruda o de las curvas (no cambian la grilla).

Funciones
---------
- `logaritmo(df, ...)`: aplica el logaritmo natural a una serie cruda fecha × columnas.
- `transformar(X, ...)`: lleva una matriz de curvas a la escala en que se modela.
- `a_escala_original(X, ...)`: deshace `transformar`, en curvas, pronósticos o bandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["TRANSFORMACIONES", "a_escala_original", "logaritmo", "transformar"]

TRANSFORMACIONES = (None, "log")


def logaritmo(df: pd.DataFrame, columnas=None) -> pd.DataFrame:
    """Logaritmo natural, punto a punto.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas.
    columnas : iterable de str o None, por defecto None
        Columnas a transformar; None toma todas las numéricas.

    Devuelve
    --------
    pd.DataFrame
        Copia de `df` con esas columnas en log; el resto no cambia.

    Restricciones
    -------------
    - Exige valores positivos, porque log(0) no está definido (ValueError).
    - Los NA quedan NA.
    """
    D = df.copy()
    cols = list(columnas) if columnas is not None else list(D.select_dtypes("number").columns)
    if (D[cols] <= 0).any().any():
        raise ValueError("Hay valores ≤ 0: el logaritmo no está definido.")
    D[cols] = np.log(D[cols])
    return D


def transformar(X, transformacion: str | None = None) -> np.ndarray:
    """Transformación punto a punto de las curvas; no hay look-ahead.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en la escala original.
    transformacion : {None, "log"}, por defecto None
        None deja X sin cambios; "log" es el logaritmo natural.

    Devuelve
    --------
    np.ndarray (T, G)
        Curvas transformadas, siempre una copia.

    Restricciones
    -------------
    - "log" exige X > 0 (ValueError); otra transformación da ValueError.
    - Los NaN se conservan.
    """
    X = np.asarray(X, dtype=float)
    if transformacion is None:
        return X.copy()
    if transformacion == "log":
        if np.any(X <= 0):
            raise ValueError("Hay valores <= 0: el logaritmo no está definido.")
        return np.log(X)
    raise ValueError(f"transformacion debe ser una de {TRANSFORMACIONES}; recibido {transformacion!r}.")


def a_escala_original(X, transformacion: str | None = None) -> np.ndarray:
    """Inversa de `transformar`, punto a punto.

    Parámetros
    ----------
    X : array-like
        Curvas, pronósticos o límites de banda en la escala del modelo.
    transformacion : {None, "log"}, por defecto None
        La que se usó en `transformar`; None deja X sin cambios y "log" aplica la exponencial.

    Devuelve
    --------
    np.ndarray
        Valores en la escala original, con la forma de X; siempre una copia.

    Restricciones
    -------------
    - Otra transformación da ValueError. Los NaN se conservan.
    - Los cuantiles se conservan, así que la banda mantiene su cobertura. La media no: la
      exponencial de una media en log estima la mediana en la escala original, no la media.
    """
    X = np.asarray(X, dtype=float)
    if transformacion is None:
        return X.copy()
    if transformacion == "log":
        return np.exp(X)
    raise ValueError(f"transformacion debe ser una de {TRANSFORMACIONES}; recibido {transformacion!r}.")
