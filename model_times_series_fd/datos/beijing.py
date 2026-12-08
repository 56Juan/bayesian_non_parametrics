"""Curvas diarias de contaminación de Beijing (UCI 501, PRSA, 12 estaciones, horario).

Convención: un día (hora local de Beijing) tiene G = 24 horas; tau_g = g / 24, g = 1..24,
y el valor g es la lectura de la hora g - 1. Las estaciones se promedian con las que haya
en cada hora; una hora sin ninguna estación se interpola linealmente en el tiempo y su
día queda marcado en `incompleto`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["RUTA_BEIJING", "leer_beijing", "curvas_beijing"]

RUTA_BEIJING = Path(__file__).resolve().parents[2] / "data" / "raw" / "beijing_prsa"


def leer_beijing(ruta=RUTA_BEIJING, variable: str = "PM2.5") -> pd.DataFrame:
    """Horas × estaciones de `variable`, con todas las horas del rango (NA donde falta)."""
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


def curvas_beijing(datos: pd.DataFrame, estaciones=None, log: bool = True, piso: float = 1.0):
    """(X, unidades, tau, incompleto), con X de forma (n_dias, 24).

    estaciones = None promedia todas; una lista promedia esas. log = True aplica
    log(max(promedio, piso)).
    """
    D = datos if estaciones is None else datos[list(estaciones)]
    v = D.mean(axis=1)
    falta = v.isna()
    v = v.interpolate(limit_direction="both")
    if log:
        v = np.log(np.maximum(v, piso))
    dias = v.index.normalize()
    X = pd.DataFrame({"v": v.to_numpy(), "u": dias, "g": v.index.hour}).pivot(
        index="u", columns="g", values="v")
    incompleto = falta.groupby(dias).any().reindex(X.index)
    tau = np.arange(1, 25) / 24
    return X.to_numpy(float), X.index, tau, incompleto.to_numpy(bool)
