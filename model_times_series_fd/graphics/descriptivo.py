"""Gráficos del descriptivo de una serie cruda: un `DataFrame` fecha × columnas (velas,
estaciones, clientes). Sirven igual para las tres series de `datos`; acompañan a
`analisis.descriptivo`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analisis.descriptivo import resumen_atipicos

__all__ = ["histogramas", "serie_cruda"]


def _columnas(df: pd.DataFrame, columnas, max_columnas: int) -> list:
    num = list(df.select_dtypes("number").columns)
    return list(columnas) if columnas is not None else num[:max_columnas]


def _grilla(n: int, ncols: int, alto: float):
    filas = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(filas, ncols, figsize=(4.2 * ncols, alto * filas), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def serie_cruda(df: pd.DataFrame, columnas=None, desde=None, hasta=None, max_columnas: int = 6):
    """Un panel por columna con la serie en el tiempo (los NA quedan como cortes), entre
    `desde` y `hasta`. Sin `columnas`, las primeras `max_columnas` numéricas."""
    cols = _columnas(df, columnas, max_columnas)
    D = df.loc[desde:hasta, cols]
    fig, axes = plt.subplots(len(cols), 1, figsize=(14, 1.8 * len(cols)), sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], cols):
        ax.plot(D.index, D[c], lw=0.4, c="k")
        n_na = int(D[c].isna().sum())
        ax.set_title(f"{c}  (NA: {n_na})", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def histogramas(df: pd.DataFrame, columnas=None, bins: int = 60, metodo: str = "iqr",
                umbral: float | None = None, log: bool = False, max_columnas: int = 12, ncols: int = 4):
    """Histograma por columna con los límites de atípicos (`metodo`, `umbral`) en rojo."""
    cols = _columnas(df, columnas, max_columnas)
    D = df[cols]
    lim = resumen_atipicos(D, metodo, umbral)
    fig, axes = _grilla(len(cols), ncols, 2.6)
    for ax, c in zip(axes, cols):
        ax.hist(D[c].dropna(), bins=bins, color="0.6", log=log)
        for v in lim.loc[c, ["limite_inf", "limite_sup"]]:
            ax.axvline(v, c="C3", lw=0.8, ls="--")
        ax.set_title(c, fontsize=9)
    fig.tight_layout()
    return fig
