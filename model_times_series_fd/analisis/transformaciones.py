"""Transformaciones de una serie cruda fecha × columnas, punto a punto (no cambian la grilla)."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["logaritmo"]


def logaritmo(df: pd.DataFrame, columnas=None) -> pd.DataFrame:
    """Log natural de `columnas` (por defecto, las numéricas). Los NA quedan NA; exige valores
    positivos, porque log(0) no está definido."""
    D = df.copy()
    cols = list(columnas) if columnas is not None else list(D.select_dtypes("number").columns)
    if (D[cols] <= 0).any().any():
        raise ValueError("Hay valores ≤ 0: el logaritmo no está definido.")
    D[cols] = np.log(D[cols])
    return D
