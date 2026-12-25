"""Gráficos del notebook del FGARCH funcional (`04_FGARCH`).

Los de evaluación reciben el dict de `pipelines.fgarch.evaluar_varianza`; `fechas` son las de
las filas que se grafican.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["validacion_qlike", "sigma_en_tiempo", "volatilidad_integrada", "perfil_sigma",
           "nucleos_fgarch", "lyapunov", "qlike_acumulado", "bandas_en_secuencia"]


def validacion_qlike(tabla: pd.DataFrame, ax=None):
    """QLIKE de validación según M, una línea por (base, estimador); referencias horizontales.
    El eje y se corta un poco sobre la peor referencia: los candidatos que explotan (σ² ≈ 0 en
    algún τ) o no se pudieron ajustar quedan como triángulos en el borde superior."""
    ax = ax or plt.subplots(figsize=(8, 4))[1]
    refs = tabla[tabla["base"].isin(["constante", "ewma"])]["qlike_val"]
    fg = tabla[~tabla["base"].isin(["constante", "ewma"])]
    finitos = np.concatenate([refs[np.isfinite(refs)], fg["qlike_val"][np.isfinite(fg["qlike_val"])]])
    lo, hi = finitos.min(), refs[np.isfinite(refs)].max()
    margen = 0.3 * max(hi - lo, 1e-6)
    techo = hi + margen
    for j, ((base, est), t) in enumerate(fg.groupby(["base", "estimador"])):
        t = t.sort_values("M")
        q = t["qlike_val"].to_numpy()
        fuera = ~np.isfinite(q) | (q > techo)
        ax.plot(t["M"], np.where(fuera, np.nan, q), "o-", ms=4, lw=1, c=f"C{j}", label=f"{base} {est}")
        ax.plot(t["M"][fuera], np.full(fuera.sum(), techo), "^", c=f"C{j}", ms=6)
    for ref, ls in (("constante", "--"), ("ewma", ":")):
        q = tabla.loc[tabla["base"] == ref, "qlike_val"]
        if len(q):
            ax.axhline(float(q.iloc[0]), c="k", ls=ls, lw=0.9, label=ref)
    ax.set_ylim(lo - 0.1 * margen, techo + 0.1 * margen)
    ax.set(xlabel="M", ylabel="QLIKE de validación",
           title="QLIKE de validación según M (▲: fuera de escala o sin ajuste)")
    ax.legend(fontsize=8, ncol=2)
    return ax


def sigma_en_tiempo(S2, fechas, tau, corte=None, ax=None, titulo: str = "σ(τ) condicional"):
    """Mapa de calor de log σ_{t|t-1}(τ): días en el eje x, τ en el y; línea en `corte`."""
    fechas = pd.DatetimeIndex(fechas)
    ax = ax or plt.subplots(figsize=(14, 3.6))[1]
    im = ax.pcolormesh(fechas, tau, 0.5 * np.log(np.asarray(S2)).T, shading="nearest",
                       cmap="magma", rasterized=True)
    if corte is not None:
        ax.axvline(pd.Timestamp(corte), c="w", lw=1, ls="--")
    plt.colorbar(im, ax=ax, label="log σ")
    ax.set(ylabel="τ", title=titulo)
    return ax


def volatilidad_integrada(Y, varianzas: dict, fechas, tau, corte=None, ax=None, suavizar: int = 1):
    """∫y_t² dτ (gris) y ∫σ²_{t|t-1} dτ de cada modelo, en escala log; `suavizar` días de media
    móvil para ∫y²."""
    w = pesos_normalizados(tau)
    fechas = pd.DatetimeIndex(fechas)
    ax = ax or plt.subplots(figsize=(14, 3.6))[1]
    y2 = pd.Series(np.asarray(Y) ** 2 @ w, index=fechas).rolling(suavizar, min_periods=1).mean()
    ax.plot(fechas, y2, c="0.6", lw=0.6, label="∫y²" + (f" (media {suavizar} d)" if suavizar > 1 else ""))
    for nom, S2 in varianzas.items():
        ax.plot(fechas, np.asarray(S2) @ w, lw=1, label=f"∫σ² {nom}")
    if corte is not None:
        ax.axvline(pd.Timestamp(corte), c="k", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_title("volatilidad integrada: observada y condicional")
    ax.legend(fontsize=8, ncol=3)
    return ax


def perfil_sigma(varianzas: dict, tau, Y=None, ax=None, titulo: str = "σ(τ) medio en la prueba"):
    """Media temporal de σ_{t|t-1}(τ) por modelo; con `Y`, la raíz de la media de y² (puntos)."""
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    if Y is not None:
        ax.plot(tau, np.sqrt(np.mean(np.asarray(Y) ** 2, axis=0)), "k.", ms=3, label="√media y²")
    for nom, S2 in varianzas.items():
        ax.plot(tau, np.sqrt(np.asarray(S2)).mean(axis=0), lw=1.2, label=nom)
    ax.set(xlabel="τ", title=titulo)
    ax.legend(fontsize=8)
    return ax


def nucleos_fgarch(modelo, tau, axes=None, titulo: str = ""):
    """δ(τ), α(τ, s) y β(τ, s) en la grilla."""
    axes = axes if axes is not None else plt.subplots(1, 3, figsize=(16, 4))[1]
    axes[0].plot(tau, modelo.omega(), c="C0")
    axes[0].set(xlabel="τ", title=f"{titulo} intercepto δ(τ)")
    for a, K, nom in ((axes[1], modelo.nucleo_alpha(), "α(τ, s)"),
                      (axes[2], modelo.nucleo_beta(), "β(τ, s)")):
        lim = float(np.max(np.abs(K))) or 1.0
        im = a.imshow(K, origin="lower", extent=(tau[0], tau[-1], tau[0], tau[-1]),
                      cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        plt.colorbar(im, ax=a)
        a.set(xlabel="s", ylabel="τ", title=f"{titulo} {nom}")
    return axes


def lyapunov(resumen: pd.DataFrame, ax=None):
    """Persistencia (radio espectral del operador medio) y exponentes de Lyapunov "hs" y
    "producto" de cada FGARCH finalista; estacionario si producto < 0."""
    t = resumen.dropna(subset=["lyapunov_producto"])
    ax = ax or plt.subplots(figsize=(9, 3.8))[1]
    x = np.arange(len(t))
    ax.bar(x - 0.27, t["persistencia"] - 1, 0.27, label="persistencia − 1")
    ax.bar(x, t["lyapunov_hs"], 0.27, label="Lyapunov HS (suficiente)")
    ax.bar(x + 0.27, t["lyapunov_producto"], 0.27, label="Lyapunov producto")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(x, t["modelo"], rotation=20, ha="right", fontsize=8)
    ax.set_title("estacionariedad: < 0 es estable")
    ax.legend(fontsize=8)
    return ax


def qlike_acumulado(ev: dict, modelo: str, rivales, fechas, ax=None):
    """Σ (QLIKE del modelo − QLIKE del rival) en la prueba; bajando = gana el modelo."""
    P = ev["perdidas"]
    L = P[(modelo, 1)]
    ax = ax or plt.subplots(figsize=(12, 3.4))[1]
    for riv in rivales:
        if (riv, 1) in P and riv != modelo:
            ax.plot(pd.DatetimeIndex(fechas), np.cumsum(L - P[(riv, 1)]), lw=1, label=riv)
    ax.axhline(0, c="k", lw=0.6)
    ax.set_title(f"QLIKE acumulada de {modelo} menos la del rival; < 0 gana {modelo}")
    ax.legend(fontsize=8, ncol=4)
    return ax


def bandas_en_secuencia(ev: dict, modelos, fechas, G: int, banda: str = "puntual", dias: int = 7,
                        desde: int = 0, ax=None):
    """`dias` días de prueba seguidos: observado, pronóstico de media y la banda de cada modelo."""
    s = slice(desde, desde + dias)
    obs = ev["obs"][s]
    x = np.arange(obs.size)
    ax = ax or plt.subplots(figsize=(14, 3.6))[1]
    ax.plot(x, obs.ravel(), c="k", lw=0.9, label="observado")
    pred = None
    for j, nom in enumerate(modelos):
        pred, li, ls = ev["pronosticos"][(nom, 1, banda)]
        ax.fill_between(x, li[s].ravel(), ls[s].ravel(), color=f"C{j}", alpha=0.18, label=nom)
        ax.plot(x, li[s].ravel(), c=f"C{j}", lw=0.5)
        ax.plot(x, ls[s].ravel(), c=f"C{j}", lw=0.5)
    if pred is not None:
        ax.plot(x, pred[s].ravel(), c="C3", lw=1, ls="--", label="media")
    f = pd.DatetimeIndex(fechas)[s]
    for k in range(1, len(f)):
        ax.axvline(k * G - 0.5, c="gray", lw=0.4)
    ax.set_xticks(np.arange(len(f)) * G + G / 2, [d.strftime("%Y-%m-%d") for d in f], fontsize=8)
    ax.set_title(f"bandas {banda} a un paso, días de prueba seguidos")
    ax.legend(fontsize=8, ncol=4)
    return ax
