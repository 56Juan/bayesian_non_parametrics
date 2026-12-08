"""Gráficos del descriptivo de una serie cruda: un `DataFrame` fecha × columnas (velas,
estaciones, clientes). Sirven igual para las tres series de `datos`; acompañan a
`analisis.descriptivo`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analisis.descriptivo import marcar_atipicos, resumen_atipicos

__all__ = ["histogramas", "mapa_faltantes", "perfil_por_periodo", "serie_con_atipicos",
           "serie_cruda"]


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


def mapa_faltantes(df: pd.DataFrame, periodo: str = "MS"):
    """% de NA por `periodo` (filas) y columna: dónde y cuándo falta la serie."""
    P = 100 * df.select_dtypes("number").isna().resample(periodo).mean()
    fig, ax = plt.subplots(figsize=(14, 0.5 + 0.25 * min(P.shape[1], 40)))
    im = ax.imshow(P.T.to_numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=max(P.to_numpy().max(), 1),
                   interpolation="nearest")
    ax.set_yticks(range(P.shape[1]) if P.shape[1] <= 40 else [])
    ax.set_yticklabels(P.columns if P.shape[1] <= 40 else [], fontsize=7)
    marcas = np.linspace(0, len(P) - 1, min(len(P), 12)).astype(int)
    ax.set_xticks(marcas)
    ax.set_xticklabels([P.index[i].strftime("%Y-%m-%d") for i in marcas], rotation=45, fontsize=7)
    ax.set_title(f"% de NA por período ({periodo})")
    fig.colorbar(im, ax=ax, label="% NA")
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


def serie_con_atipicos(df: pd.DataFrame, columna, metodo: str = "iqr", umbral: float | None = None,
                       desde=None, hasta=None):
    """Una columna en el tiempo con los atípicos (`metodo`, `umbral`) marcados en rojo."""
    s = df[[columna]]
    m = marcar_atipicos(s, metodo, umbral)[columna].loc[desde:hasta]
    s = s[columna].loc[desde:hasta]
    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(s.index, s, lw=0.4, c="k")
    ax.plot(s.index[m], s[m], ".", c="C3", ms=3, label=f"atípicos {metodo} ({int(m.sum())})")
    ax.set_title(str(columna), loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def perfil_por_periodo(df: pd.DataFrame, columnas=None, por: str = "hour", max_columnas: int = 6):
    """Media y banda 10–90 % de cada columna según `por` ("hour", "dayofweek", "month"):
    la forma típica dentro del día, la semana o el año."""
    cols = _columnas(df, columnas, max_columnas)
    D = df[cols]
    clave = getattr(D.index, por)
    g = D.groupby(clave)
    media, q10, q90 = g.mean(), g.quantile(0.1), g.quantile(0.9)
    fig, axes = _grilla(len(cols), min(len(cols), 3), 2.6)
    for ax, c in zip(axes, cols):
        ax.fill_between(media.index, q10[c], q90[c], color="C0", alpha=0.2)
        ax.plot(media.index, media[c], c="C0")
        ax.set(title=c, xlabel=por)
        ax.title.set_fontsize(9)
    fig.tight_layout()
    return fig
