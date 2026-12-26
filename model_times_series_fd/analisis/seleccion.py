"""Selección del conjunto de trabajo sobre una serie cruda fecha × columnas: rango de fechas y
columnas. No rellena ni transforma.

Funciones
---------
- `seleccionar(df, desde, hasta, ...)`: recorta la serie a un rango de días y, si se dan, a unas
  columnas.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["seleccionar"]


def seleccionar(df: pd.DataFrame, desde, hasta, columnas=None) -> pd.DataFrame:
    """Recorta la serie a un rango de días y, si se dan, a unas columnas.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda con `DatetimeIndex`, con o sin zona horaria.
    desde : str o fecha
        Primer día, inclusive.
    hasta : str o fecha
        Último día, inclusive y completo.
    columnas : iterable de str o None, por defecto None
        Columnas a conservar; None las deja todas.

    Devuelve
    --------
    pd.DataFrame
        Las filas y columnas pedidas, sin rellenar ni transformar.

    Restricciones
    -------------
    - Las fechas se comparan en la hora local del reloj del índice.
    - KeyError si alguna columna no existe; un rango sin datos devuelve un `DataFrame` vacío.
    """
    i = df.index
    dia = (i.tz_localize(None) if i.tz is not None else i).normalize()  # fecha local del reloj
    ini, fin = (pd.Timestamp(f).tz_localize(None).normalize() for f in (desde, hasta))
    sel = df[(dia >= ini) & (dia <= fin)]
    return sel if columnas is None else sel[list(columnas)]
