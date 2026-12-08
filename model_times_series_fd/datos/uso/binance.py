"""Lectura de las velas crudas de Binance (5 min, UTC) desde data/raw."""

from __future__ import annotations

import pandas as pd

from ..rutas import RUTA_BTC

__all__ = ["leer_velas"]


def leer_velas(ruta=RUTA_BTC, frecuencia: str = "5min") -> pd.DataFrame:
    """Velas indexadas por `open_time` (UTC), todas las columnas del archivo, con el
    calendario completo de días enteros cada `frecuencia`: NA donde falta una vela."""
    d = pd.read_csv(ruta)
    d.index = pd.to_datetime(d.pop("open_time"), utc=True, format="ISO8601")
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        raise ValueError("open_time con duplicados o desordenado.")
    idx = pd.date_range(d.index[0].floor("D"), d.index[-1].floor("D") + pd.Timedelta("1D"),
                        freq=frecuencia, inclusive="left")
    return d.reindex(idx)
