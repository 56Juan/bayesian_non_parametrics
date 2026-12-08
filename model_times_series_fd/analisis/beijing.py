"""Curvas diarias de contaminación de Beijing a partir de las lecturas crudas por estación.

Convención: un día (hora local de Beijing) tiene G = 24 horas; tau_g = g / 24, g = 1..24,
y el valor g es la lectura de la hora g - 1. Las estaciones se promedian con las que haya
en cada hora; una hora sin ninguna estación se interpola linealmente en el tiempo y su
día queda marcado en `incompleto`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["curvas_beijing"]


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
