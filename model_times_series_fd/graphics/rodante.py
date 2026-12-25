"""Gráficos del análisis de la serie antes de modelar (notebook rodante, sección 2).

Funciones
---------
- `nivel_en_el_tiempo(X, tau, unidades, ...)`: dibuja el nivel ∫X_t en el tiempo con su media móvil
  y los días imputados.
- `perfil_intradia(X, tau, ...)`: dibuja la media por τ de todos los días, con bandas 10–90 % y
  25–75 %.
- `autocorrelacion_nivel(X, tau, ...)`: dibuja la autocorrelación del nivel ∫X_t, con la banda de
  ruido blanco.
- `distribucion_valores(X, ...)`: dibuja el histograma de todos los valores, crudo y en log.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["nivel_en_el_tiempo", "perfil_intradia", "autocorrelacion_nivel",
           "distribucion_valores"]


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


def autocorrelacion_nivel(X, tau, rezagos: int = 21, ax=None):
    """Autocorrelación del nivel ∫X_t, con la banda ±1.96/√T.

    Un pico en 7 sugiere el rezago semanal.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    rezagos : int, por defecto 21
        Mayor rezago a mostrar, en días.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - rezagos < T, días contiguos y curvas sin NaN.
    """
    y = np.asarray(X, float) @ pesos_normalizados(tau)
    y = y - y.mean()
    acf = np.array([np.sum(y[k:] * y[:y.size - k]) for k in range(rezagos + 1)]) / np.sum(y * y)
    ax = ax or plt.subplots(figsize=(6, 3.6))[1]
    k = np.arange(1, rezagos + 1)
    ax.bar(k, acf[1:], color=["C3" if j % 7 == 0 else "C0" for j in k])
    ax.axhline(0, c="k", lw=0.6)
    b = 1.96 / np.sqrt(y.size)
    ax.axhspan(-b, b, color="0.8", alpha=0.5)
    ax.set(xlabel="rezago (días)", title="autocorrelación del nivel (rojo: múltiplos de 7)")
    return ax


def distribucion_valores(X, axes=None, bins: int = 80):
    """Histograma de todos los valores, crudo y en log: asimetría y escala.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas; se juntan todos los puntos.
    axes : arreglo de 2 Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    bins : int, por defecto 80
        Número de barras.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - El panel en log sólo se dibuja si todos los valores son positivos (un NaN también lo impide).
    """
    v = np.asarray(X, float).ravel()
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(12, 3.4))[1]
    axes[0].hist(v, bins=bins, color="C0")
    axes[0].set_title("valores, escala cruda")
    if np.all(v > 0):
        axes[1].hist(np.log(v), bins=bins, color="C1")
        axes[1].set_title("valores, escala log")
    else:
        axes[1].set_title("log no definido: hay valores ≤ 0")
    return axes
