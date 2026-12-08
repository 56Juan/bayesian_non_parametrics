"""Gráficos del FAR por correlación canónica funcional (`models.far.far_cca`).

`mapa_validacion` recibe los errores de la `Seleccion` ({(k, suavidad): RMSE_F}) de
`seleccionar_canonico` (o la `Seleccion` misma); los demás, un
`FARCanonico` ajustado. Todos dibujan en `ax` (o en ejes nuevos) y devuelven los ejes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["mapa_validacion", "correlaciones", "pesos", "cargas"]


def mapa_validacion(errores: dict, elegido=None, tope: float = 5.0, titulo: str | None = None,
                    ax=None):
    """RMSE_F de validación sobre (k, suavidad), en % sobre el mínimo (el color satura en
    `tope` %); `elegido` = (k, suavidad) va en un círculo."""
    errores = getattr(errores, "errores", errores)          # acepta una `Seleccion`
    t = pd.Series(errores).unstack().sort_index()           # filas k, columnas suavidad
    minimo = np.nanmin(t.to_numpy())
    ks, ss = list(t.index), list(t.columns)
    ax = ax or plt.subplots(figsize=(6, 3.4))[1]
    im = ax.imshow(100 * (t.T.to_numpy() / minimo - 1), origin="lower", aspect="auto",
                   cmap="Blues", vmin=0, vmax=tope)
    ax.figure.colorbar(im, ax=ax, extend="max", pad=0.02, label="% sobre el mínimo")
    linea2 = f"RMSE_F de validación, mínimo {minimo:.4g}"
    if elegido is not None:
        ax.plot(ks.index(elegido[0]), ss.index(elegido[1]), "o", mfc="none", mec="C3", mew=2, ms=11)
        linea2 += f"; elegido (círculo): k = {elegido[0]}, suavidad = {elegido[1]:g}"
    paso = max(1, len(ks) // 30)
    ax.set_xticks(range(0, len(ks), paso), ks[::paso])
    ax.set_yticks(range(len(ss)), [f"{s:g}" for s in ss])
    ax.set(xlabel="k", ylabel="suavidad")
    ax.set_title(f"{titulo}\n{linea2}" if titulo else linea2, fontsize=9)
    return ax


def correlaciones(modelo, n: int | None = None, ax=None):
    """r_j² (`importancia_`) de las primeras n direcciones canónicas; en color, las k usadas."""
    r2 = modelo.importancia_[:n]
    j = np.arange(1, r2.size + 1)
    ax = ax or plt.subplots(figsize=(5, 3.4))[1]
    ax.bar(j, r2, color=np.where(j <= modelo.d_, "C0", "0.75"))
    ax.axvline(modelo.d_ + 0.5, c="k", ls="--", lw=0.8, label=f"k = {modelo.d_}")
    ax.set(xlabel="j", ylabel="r_j²", ylim=(0, 1), title="correlaciones canónicas al cuadrado")
    ax.legend(fontsize=8)
    return ax


def pesos(modelo, n: int = 3, axes=None):
    """Primeros n pesos canónicos b_j(s), un panel por rezago (los bloques de `pesos_`)."""
    G, L = modelo.tau.size, modelo.rezagos_
    axes = np.atleast_1d(axes if axes is not None
                         else plt.subplots(1, len(L), figsize=(5 * len(L), 3.4))[1])
    for a, (i, ax) in enumerate(zip(L, axes)):
        for j in range(min(n, modelo.d_)):
            ax.plot(modelo.tau, modelo.pesos_[j, a * G:(a + 1) * G], c=f"C{j}", lw=1.3,
                    label=f"b_{j + 1} (r² = {modelo.importancia_[j]:.2f})")
        ax.axhline(0, c="gray", lw=0.5)
        ax.set(xlabel="s (curva de hoy)" if i == 1 else f"s (curva de t − {i - 1})",
               title=f"pesos canónicos b_j, rezago {i}")
        ax.legend(fontsize=8)
    return axes


def cargas(modelo, n: int = 3, ax=None):
    """Primeras n cargas a_j(τ): lo que suma cada factor <S_t, b_j> a la curva pronosticada."""
    ax = ax or plt.subplots(figsize=(5, 3.4))[1]
    for j in range(min(n, modelo.d_)):
        ax.plot(modelo.tau, modelo.cargas_[j], c=f"C{j}", lw=1.3, label=f"a_{j + 1}")
    ax.axhline(0, c="gray", lw=0.5)
    ax.set(xlabel="τ (pronóstico)", title="cargas a_j")
    ax.legend(fontsize=8)
    return ax
