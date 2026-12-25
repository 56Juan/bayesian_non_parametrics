"""Lectura de las velas crudas de Binance (5 min, UTC) desde data/raw.

Funciones
---------
- `leer_velas(...)`: lee las velas crudas, indexadas por `open_time` (UTC) y con el calendario
  completo.
"""

from __future__ import annotations

import pandas as pd

from ..rutas import RUTA_BTC

__all__ = ["leer_velas"]


def leer_velas(ruta=RUTA_BTC, frecuencia: str = "5min") -> pd.DataFrame:
    """Velas crudas indexadas por `open_time` (UTC), con el calendario completo.

    Parámetros
    ----------
    ruta : str o Path, por defecto RUTA_BTC
        CSV que deja `descargar_velas`.
    frecuencia : str, por defecto '5min'
        Paso de la grilla, en la notación de pandas.

    Devuelve
    --------
    pd.DataFrame
        Todas las columnas del archivo, en días enteros cada `frecuencia`; NA donde falta una vela.

    Restricciones
    -------------
    - ValueError si `open_time` tiene duplicados o está desordenado.
    - `frecuencia` debe ser la del archivo: las velas fuera de esa grilla se descartan.
    - No rellena ni transforma.
    """
    d = pd.read_csv(ruta)
    d.index = pd.to_datetime(d.pop("open_time"), utc=True, format="ISO8601")
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        raise ValueError("open_time con duplicados o desordenado.")
    idx = pd.date_range(d.index[0].floor("D"), d.index[-1].floor("D") + pd.Timedelta("1D"),
                        freq=frecuencia, inclusive="left")
    return d.reindex(idx)
