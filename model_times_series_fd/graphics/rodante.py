"""Gráficos del análisis de la serie antes de modelar (notebook rodante, sección 2).

Funciones
---------
- `nivel_en_el_tiempo(X, tau, unidades, ...)`: dibuja el nivel ∫X_t en el tiempo con su media móvil
  y los días imputados.
- `perfil_intradia(X, tau, ...)`: dibuja la media por τ de todos los días, con bandas 10–90 % y
  25–75 %.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["nivel_en_el_tiempo", "perfil_intradia"]


def nivel_en_el_tiempo(X, tau, unidades, incompleto=None, ventana: int = 365, ax=None):
    """Nivel ∫X_t en el tiempo con su media móvil y los días imputados.

    Sirve para ver cambios de nivel antes de modelar.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    incompleto : array-like de bool (T,) o None, por defecto None
        Días con puntos imputados, que se marcan.
    ventana : int, por defecto 365
        Días de la media móvil.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - La media móvil parte cuando hay `ventana` días completos.
    - No valida las formas: los errores de dimensión los da matplotlib o NumPy.
    """
    u = pd.DatetimeIndex(unidades)
    nivel = pd.Series(np.asarray(X, float) @ pesos_normalizados(tau), index=u)
    ax = ax or plt.subplots(figsize=(12, 3.6))[1]
    ax.plot(u, nivel, lw=0.5, c="0.4", label="nivel diario")
    ax.plot(u, nivel.rolling(ventana).mean(), lw=1.6, c="C0", label=f"media móvil {ventana} días")
    if incompleto is not None and np.any(incompleto):
        inc = np.asarray(incompleto, bool)
        ax.plot(u[inc], nivel[inc], "x", c="C3", ms=4, label=f"imputados ({inc.sum()})")
    ax.set_title("nivel ∫X_t(τ)dτ")
    ax.legend(fontsize=8)
    return ax


def perfil_intradia(X, tau, ax=None):
    """Media por τ de todos los días, con las bandas 10–90 % y 25–75 %.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Curvas sin NaN: un faltante deja su columna sin banda ni media.
    """
    X = np.asarray(X, float)
    ax = ax or plt.subplots(figsize=(6, 3.6))[1]
    q = np.quantile(X, [0.1, 0.25, 0.75, 0.9], axis=0)
    ax.fill_between(tau, q[0], q[3], color="C0", alpha=0.15, label="10–90 %")
    ax.fill_between(tau, q[1], q[2], color="C0", alpha=0.3, label="25–75 %")
    ax.plot(tau, X.mean(axis=0), c="C0", lw=2, label="media")
    ax.set(xlabel="τ", title="perfil intradía")
    ax.legend(fontsize=8)
    return ax
