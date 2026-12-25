"""Gráficos del descriptivo de una serie cruda: un `DataFrame` fecha × columnas (velas,
estaciones, clientes). Sirven igual para las tres series de `datos`; acompañan a
`analisis.descriptivo`.

Funciones
---------
- `serie_cruda(df, ...)`: dibuja la serie en el tiempo, un panel por columna.
- `histogramas(df, ...)`: dibuja un histograma por columna, con los límites de atípicos en rojo.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..analisis.descriptivo import resumen_atipicos

__all__ = ["histogramas", "serie_cruda"]


def _columnas(df: pd.DataFrame, columnas, max_columnas: int) -> list:
    """Columnas a dibujar.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda.
    columnas : iterable de str o None
        Columnas pedidas; None toma las primeras numéricas.
    max_columnas : int
        Tope cuando `columnas` es None.

    Devuelve
    --------
    list
        Nombres de las columnas.

    Restricciones
    -------------
    - No comprueba que las columnas pedidas existan.
    """
    num = list(df.select_dtypes("number").columns)
    return list(columnas) if columnas is not None else num[:max_columnas]


def _grilla(n: int, ncols: int, alto: float):
    """Figura con n paneles en filas de `ncols`; los sobrantes quedan ocultos.

    Parámetros
    ----------
    n : int
        Número de paneles.
    ncols : int
        Paneles por fila.
    alto : float
        Alto de cada fila, en pulgadas.

    Devuelve
    --------
    tuple[Figure, iterador de Axes]
        La figura y sus ejes, en orden de lectura.

    Restricciones
    -------------
    - n >= 1 y ncols >= 1.
    """
    filas = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(filas, ncols, figsize=(4.2 * ncols, alto * filas), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def serie_cruda(df: pd.DataFrame, columnas=None, desde=None, hasta=None, max_columnas: int = 6):
    """Serie en el tiempo, un panel por columna; los NA quedan como cortes.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex` ordenado.
    columnas : iterable de str o None, por defecto None
        Columnas a dibujar; None, las primeras `max_columnas` numéricas.
    desde : str, fecha o None, por defecto None
        Primera fecha; None parte del inicio.
    hasta : str, fecha o None, por defecto None
        Última fecha; None llega al final.
    max_columnas : int, por defecto 6
        Tope de paneles cuando `columnas` es None.

    Devuelve
    --------
    matplotlib.figure.Figure
        La figura.

    Restricciones
    -------------
    - Al menos una columna numérica. El título informa los NA del tramo dibujado.
    """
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
    """Histograma por columna con los límites de atípicos en rojo.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas.
    columnas : iterable de str o None, por defecto None
        Columnas a dibujar; None, las primeras `max_columnas` numéricas.
    bins : int, por defecto 60
        Número de barras.
    metodo : {"iqr", "mad"}, por defecto 'iqr'
        Regla de atípicos (ver `analisis.resumen_atipicos`).
    umbral : float o None, por defecto None
        Multiplicador de la regla; None usa su valor por defecto.
    log : bool, por defecto False
        True pone la frecuencia (eje y) en escala log.
    max_columnas : int, por defecto 12
        Tope de paneles cuando `columnas` es None.
    ncols : int, por defecto 4
        Paneles por fila.

    Devuelve
    --------
    matplotlib.figure.Figure
        La figura.

    Restricciones
    -------------
    - Las columnas deben ser numéricas; los NA se omiten.
    - ValueError si `metodo` no es válido.
    """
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
