"""Transformaciones de una serie cruda fecha × columnas, punto a punto (no cambian la grilla).

Funciones
---------
- `logaritmo(df, ...)`: aplica el logaritmo natural, punto a punto.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["logaritmo"]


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
