"""Lectura de las lecturas crudas de Beijing (UCI 501, PRSA, 12 estaciones, horario) desde data/raw."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..rutas import RUTA_BEIJING

__all__ = ["leer_beijing"]


def leer_beijing(ruta=RUTA_BEIJING, variable: str = "PM2.5") -> pd.DataFrame:
    """Horas × estaciones de `variable`, con el calendario completo de días enteros: NA
    donde falta la lectura."""
    series = []
    for f in sorted(Path(ruta).glob("PRSA_Data_*.csv")):
        d = pd.read_csv(f, usecols=["year", "month", "day", "hour", variable, "station"])
        d.index = pd.to_datetime(d[["year", "month", "day", "hour"]])
        if d.index.has_duplicates:
            raise ValueError(f"Horas duplicadas en {f.name}.")
        series.append(d[variable].rename(d["station"].iloc[0]))
    if not series:
        raise FileNotFoundError(f"No hay archivos PRSA_Data_*.csv en {ruta}.")
    D = pd.concat(series, axis=1).sort_index()
    idx = pd.date_range(D.index[0].floor("D"), D.index[-1].floor("D") + pd.Timedelta("1D"),
                        freq="1h", inclusive="left")
    return D.reindex(idx)
