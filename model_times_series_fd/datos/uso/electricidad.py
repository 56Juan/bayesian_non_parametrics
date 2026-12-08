"""Lectura de la carga eléctrica cruda (UCI 321, ElectricityLoadDiagrams20112014) desde data/raw."""

from __future__ import annotations

import pandas as pd

from ..rutas import RUTA_ELECTRICIDAD

__all__ = ["leer_electricidad"]


def leer_electricidad(ruta=RUTA_ELECTRICIDAD) -> pd.DataFrame:
    """Fecha × cliente (370 columnas, MT_001..MT_370), potencia media en kW de cada cuarto
    de hora. El sello es el del archivo, que marca el fin del cuarto; calendario completo
    cada 15 min, NA donde falta. Leer el archivo (710 MB) toma cerca de un minuto."""
    d = pd.read_csv(ruta, sep=";", decimal=",", index_col=0, parse_dates=True)
    d.index.name = "fecha"
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        raise ValueError("Fechas duplicadas o desordenadas.")
    return d.reindex(pd.date_range(d.index[0], d.index[-1], freq="15min"))
