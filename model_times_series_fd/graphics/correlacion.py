"""Gráficos de las correlaciones en el tiempo, escalares y funcionales (`analisis.correlacion`).

Funciones
---------
- `correlacion_resumenes(R, ...)`: dibuja la correlación entre resúmenes diarios, un panel por
  rezago.
- `acf_pacf(series, ...)`: dibuja la autocorrelación simple y parcial de cada resumen diario.
- `acf_puntos(X, ...)`: dibuja la autocorrelación de la serie punto a punto, dentro del día y con
  los días anteriores.
- `facf_fpacf(conjuntos, tau, ...)`: dibuja la autocorrelación funcional simple y parcial.
- `superficies(X, tau, ...)`: dibuja corr(X_t(τ), X_{t-h}(s)), un panel por rezago.
- `mapa_rezago_tau(conjuntos, tau, ...)`: dibuja corr(X_t(τ), X_{t-h}(τ)) según τ y el rezago.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..analisis.correlacion import (autocorrelacion, autocorrelacion_parcial, banda_facf,
                                    correlacion_rezagada, facf, fpacf)

__all__ = ["acf_pacf", "acf_puntos", "correlacion_resumenes", "facf_fpacf", "mapa_rezago_tau",
           "superficies"]

_DIVERGENTE = dict(cmap="RdBu_r", vmin=-1, vmax=1)


def _dia(h: int) -> str:
    """Nombre del día t - h para los ejes.

    Parámetros
    ----------
    h : int
        Rezago, en días.

    Devuelve
    --------
    str
        "día t" o "día t − h".

    Restricciones
    -------------
    - h >= 0; no se valida.
    """
    return "día t" if h == 0 else f"día t − {h}"


def _barras(ax, valores: dict, banda: float | dict, con_signo: bool) -> None:
    """Barras por rezago, una serie al lado de la otra, con su banda de ruido blanco.

    Parámetros
    ----------
    ax : matplotlib.axes.Axes
        Ejes donde dibujar.
    valores : dict[str, array-like]
        {nombre: valores de los rezagos 1..H}.
    banda : float o dict[str, float]
        Límite de ruido blanco, común o por serie.
    con_signo : bool
        True dibuja el límite a ambos lados de cero.

    Devuelve
    --------
    None
        Dibuja sobre `ax`.

    Restricciones
    -------------
    - Todas las series deben tener el mismo número de rezagos.
    """
    n = len(valores)
    ancho = 0.8 / n
    for j, (nombre, v) in enumerate(valores.items()):
        k = np.arange(1, len(v) + 1)
        ax.bar(k + (j - (n - 1) / 2) * ancho, v, width=ancho * 0.9, color=f"C{j}", label=nombre)
        b = banda[nombre] if isinstance(banda, dict) else banda
        for s in ((1, -1) if con_signo else (1,)):
            ax.axhline(s * b, c=f"C{j}" if isinstance(banda, dict) else "0.4", lw=1, ls="--")
    ax.axhline(0, c="k", lw=0.6)
    ax.set_xticks(k[::max(1, len(k) // 14)])
    ax.set_xlabel("rezago (días)")


def correlacion_resumenes(R: pd.DataFrame, rezagos=(0, 1), titulo: str = ""):
    """Correlación entre resúmenes diarios, un panel por rezago.

    Parámetros
    ----------
    R : pd.DataFrame (T, K)
        Resúmenes diarios (`resumenes_diarios`).
    rezagos : iterable de int, por defecto (0, 1)
        Rezagos en días; 0 es el mismo día.
    titulo : str, por defecto ''
        Título de la figura.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Un eje por rezago.

    Restricciones
    -------------
    - Las de `correlacion_rezagada`.
    """
    rezagos = list(rezagos)
    fig, axes = plt.subplots(1, len(rezagos), figsize=(4.6 * len(rezagos) + 0.6, 4.2),
                             squeeze=False, layout="constrained")
    for ax, h in zip(axes[0], rezagos):
        M = correlacion_rezagada(R, h)
        im = ax.imshow(M, **_DIVERGENTE)
        for i in range(len(M)):
            for j in range(len(M)):
                v = M.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="w" if abs(v) > 0.6 else "k")
        ax.set_xticks(range(len(M)), M.columns, rotation=40, ha="right")
        ax.set_yticks(range(len(M)), M.index)
        ax.set(xlabel=_dia(h), ylabel=_dia(0), title="mismo día" if h == 0 else f"rezago {h}")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="correlación")
    fig.suptitle(titulo)
    return axes[0]


def acf_pacf(series: dict, resumenes=("nivel",), rezagos: int = 21, nivel: float = 0.95,
             titulo: str = ""):
    """Autocorrelación simple y parcial de cada resumen diario.

    Parámetros
    ----------
    series : dict[str, pd.DataFrame]
        {nombre: resúmenes diarios}; p. ej. con y sin media semanal.
    resumenes : iterable de str, por defecto ('nivel',)
        Columnas a dibujar, una fila de paneles por cada una.
    rezagos : int, por defecto 21
        Mayor rezago, en días.
    nivel : float, por defecto 0.95
        Nivel de la banda de ruido blanco ± z/√T.
    titulo : str, por defecto ''
        Título de la figura.

    Devuelve
    --------
    arreglo (len(resumenes), 2) de matplotlib.axes.Axes
        Izquierda la simple, derecha la parcial.

    Restricciones
    -------------
    - Todas las series deben tener el mismo número de días.
    """
    resumenes = list(resumenes)
    fig, axes = plt.subplots(len(resumenes), 2, figsize=(13, 2.6 * len(resumenes) + 0.6),
                             squeeze=False, sharey="row", layout="constrained")
    T = len(next(iter(series.values())))
    b = stats.norm.ppf((1 + nivel) / 2) / np.sqrt(T)
    for fila, col in zip(axes, resumenes):
        for ax, f, nom in zip(fila, (autocorrelacion, autocorrelacion_parcial), ("ACF", "PACF")):
            _barras(ax, {n: f(R[col], rezagos)[1:] for n, R in series.items()}, b, True)
            ax.set_title(f"{nom} de {col}")
    if len(series) > 1:
        axes[0, 0].legend(fontsize=8)
    fig.suptitle(titulo)
    return axes


def acf_puntos(X, dias: int = 8, quitar_perfil: bool = True, titulo: str = "", ax=None):
    """Autocorrelación de la serie punto a punto: dentro del día y con los días anteriores.

    Une las curvas en una sola serie escalar; el eje va en días, así que las líneas verticales son
    la misma hora de los días anteriores.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    dias : int, por defecto 8
        Mayor rezago, en días.
    quitar_perfil : bool, por defecto True
        True resta la curva media, que si no domina la autocorrelación.
    titulo : str, por defecto ''
        Título del gráfico.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Días contiguos y curvas sin NaN; dias < T.
    """
    X = np.asarray(X, dtype=float)
    G = X.shape[1]
    r = autocorrelacion((X - X.mean(axis=0) if quitar_perfil else X).ravel(), dias * G)
    ax = ax or plt.subplots(figsize=(13, 3), layout="constrained")[1]
    ax.plot(np.arange(r.size) / G, r, lw=1.5, c="C0")
    ax.plot(np.arange(1, dias + 1), r[G::G], "o", ms=5, c="C0")
    for d in range(1, dias + 1):
        ax.axvline(d, c="0.85", lw=0.8, zorder=0)
        ax.annotate(f"{r[d * G]:.2f}", (d, r[d * G]), (0, 6), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.axhline(0, c="k", lw=0.6)
    ax.set(xlabel="rezago (días; los puntos son la misma hora)", ylabel="autocorrelación",
           title=titulo or "serie punto a punto")
    return ax


def facf_fpacf(conjuntos: dict, tau, rezagos: int = 14, componentes: int = 5,
               nivel: float = 0.95, titulo: str = ""):
    """Autocorrelación funcional simple y parcial, con su límite de ruido blanco.

    Parámetros
    ----------
    conjuntos : dict[str, array-like (T, G)]
        {nombre: curvas}; p. ej. con y sin media semanal.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    rezagos : int, por defecto 14
        Mayor rezago, en días.
    componentes : int, por defecto 5
        Autofunciones de la parcial.
    nivel : float, por defecto 0.95
        Nivel del límite.
    titulo : str, por defecto ''
        Título de la figura.

    Devuelve
    --------
    arreglo de 2 matplotlib.axes.Axes
        Izquierda la simple, derecha la parcial.

    Restricciones
    -------------
    - Las de `fpacf`. Los valores no tienen signo.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True, layout="constrained")
    b = {n: banda_facf(X, tau, nivel) for n, X in conjuntos.items()}
    _barras(axes[0], {n: facf(X, tau, rezagos) for n, X in conjuntos.items()}, b, False)
    _barras(axes[1], {n: fpacf(X, tau, rezagos, componentes) for n, X in conjuntos.items()}, b, False)
    axes[0].set_title("FACF")
    axes[1].set_title(f"FPACF ({componentes} componentes)")
    if len(conjuntos) > 1:
        axes[0].legend(fontsize=8)
    fig.suptitle(titulo)
    return axes


def superficies(X, tau, rezagos=(0, 1, 7), titulo: str = ""):
    """Superficie corr(X_t(τ), X_{t-h}(s)), un panel por rezago.

    Una franja vertical dice qué tramo del día anterior informa sobre todo el día de hoy; una
    diagonal, que cada hora depende de esa misma hora.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para los ejes.
    rezagos : iterable de int, por defecto (0, 1, 7)
        Rezagos en días; 0 es el mismo día.
    titulo : str, por defecto ''
        Título de la figura.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Un eje por rezago.

    Restricciones
    -------------
    - Las de `correlacion_rezagada`. Supone una grilla regular.
    """
    rezagos = list(rezagos)
    fig, axes = plt.subplots(1, len(rezagos), figsize=(4.2 * len(rezagos) + 0.6, 4),
                             squeeze=False, layout="constrained")
    lim = (0, tau[-1], 0, tau[-1])
    for ax, h in zip(axes[0], rezagos):
        im = ax.imshow(correlacion_rezagada(X, h), origin="lower", extent=lim, **_DIVERGENTE)
        ax.set(xlabel=f"s ({_dia(h)})", ylabel=f"τ ({_dia(0)})",
               title="mismo día" if h == 0 else f"rezago {h}")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="correlación")
    fig.suptitle(titulo)
    return axes[0]


def mapa_rezago_tau(conjuntos: dict, tau, rezagos: int = 14, titulo: str = ""):
    """Correlación de cada punto τ con ese mismo punto h días antes.

    Parámetros
    ----------
    conjuntos : dict[str, array-like (T, G)]
        {nombre: curvas}, un panel por cada uno.
    tau : array-like (G,)
        Grilla de τ para el eje.
    rezagos : int, por defecto 14
        Mayor rezago, en días.
    titulo : str, por defecto ''
        Título de la figura.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Un eje por conjunto.

    Restricciones
    -------------
    - Las de `correlacion_rezagada`. Supone una grilla regular.
    """
    fig, axes = plt.subplots(1, len(conjuntos), figsize=(6.2 * len(conjuntos) + 0.6, 3.8),
                             squeeze=False, layout="constrained")
    for ax, (nombre, X) in zip(axes[0], conjuntos.items()):
        M = np.stack([correlacion_rezagada(X, h, solo_diagonal=True) for h in range(1, rezagos + 1)])
        im = ax.imshow(M, origin="lower", aspect="auto", extent=(0, tau[-1], 0.5, rezagos + 0.5),
                       **_DIVERGENTE)
        ax.set_yticks(range(1, rezagos + 1, max(1, rezagos // 14)))
        ax.set(xlabel="τ", ylabel="rezago (días)", title=nombre)
    fig.colorbar(im, ax=axes[0], label="correlación")
    fig.suptitle(titulo)
    return axes[0]
