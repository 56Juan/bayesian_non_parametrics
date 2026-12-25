"""Gráficos del notebook del FGARCH funcional (`04_FGARCH`).

Los de evaluación reciben el dict de `pipelines.fgarch.evaluar_varianza`; `fechas` son las de
las filas que se grafican.

Funciones
---------
- `validacion_qlike(tabla, ...)`: dibuja la QLIKE de validación según M, una línea por (base,
  estimador).
- `sigma_en_tiempo(S2, fechas, tau, ...)`: dibuja el mapa de calor de log σ_{t|t-1}(τ), día × τ.
- `volatilidad_integrada(Y, varianzas, fechas, tau, ...)`: dibuja la volatilidad integrada
  observada, ∫y_t² dτ, y la condicional, ∫σ²_{t|t-1} dτ.
- `perfil_sigma(varianzas, tau, ...)`: dibuja la media temporal de σ_{t|t-1}(τ) por modelo.
- `nucleos_fgarch(modelo, tau, ...)`: dibuja el intercepto δ(τ) y los núcleos α(τ, s) y β(τ, s).
- `lyapunov(resumen, ...)`: dibuja la persistencia y los exponentes de Lyapunov de cada FGARCH
  finalista.
- `qlike_acumulado(ev, modelo, rivales, fechas, ...)`: dibuja la QLIKE acumulada del modelo menos
  la de cada rival.
- `bandas_en_secuencia(ev, modelos, fechas, G, ...)`: dibuja días de prueba seguidos: observado,
  pronóstico de media y la banda de cada modelo.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["validacion_qlike", "sigma_en_tiempo", "volatilidad_integrada", "perfil_sigma",
           "nucleos_fgarch", "lyapunov", "qlike_acumulado", "bandas_en_secuencia"]


def validacion_qlike(tabla: pd.DataFrame, ax=None):
    """QLIKE de validación según M, una línea por (base, estimador).

    Las referencias van como líneas horizontales. El eje y se corta un poco sobre la peor
    referencia: los candidatos que explotan (σ² ≈ 0 en algún τ) o no se pudieron ajustar quedan
    como triángulos en el borde superior.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La de `pipelines.fgarch.validar_varianza`.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - La tabla debe traer al menos una referencia ("constante" o "ewma") con QLIKE finita.
    """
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
    """Mapa de calor de log σ_{t|t-1}(τ): días en el eje x, τ en el y.

    Parámetros
    ----------
    S2 : array-like (n, G)
        Varianza condicional por día.
    fechas : array-like de fechas (n,)
        Fecha de cada fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    corte : str, fecha o None, por defecto None
        Fecha que se marca con una línea, p. ej. el inicio de la prueba.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    titulo : str, por defecto 'σ(τ) condicional'
        Título del gráfico.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - S2 estrictamente positiva, con una fila por fecha.
    """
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
    """Volatilidad integrada observada, ∫y_t² dτ, y condicional, ∫σ²_{t|t-1} dτ.

    Parámetros
    ----------
    Y : array-like (n, G)
        Curvas de innovación.
    varianzas : dict[str, array-like (n, G)]
        {modelo: varianza condicional por día}.
    fechas : array-like de fechas (n,)
        Fecha de cada fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    corte : str, fecha o None, por defecto None
        Fecha que se marca con una línea, p. ej. el inicio de la prueba.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    suavizar : int, por defecto 1
        Días de media móvil para ∫y²; 1 no suaviza.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Eje y en escala log: las integrales deben ser positivas.
    - Y y cada varianza deben tener una fila por fecha.
    """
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
    """Media temporal de σ_{t|t-1}(τ) por modelo.

    Parámetros
    ----------
    varianzas : dict[str, array-like (n, G)]
        {modelo: varianza condicional por día}.
    tau : array-like (G,)
        Grilla de τ para el eje.
    Y : array-like (n, G) o None, por defecto None
        Innovaciones; agrega la raíz de la media de y² (puntos).
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    titulo : str, por defecto 'σ(τ) medio en la prueba'
        Título del gráfico.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Varianzas no negativas y sin NaN.
    - Por Jensen, la media de σ no supera la raíz de la media de σ²: los puntos pueden quedar sobre
      las líneas.
    """
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    if Y is not None:
        ax.plot(tau, np.sqrt(np.mean(np.asarray(Y) ** 2, axis=0)), "k.", ms=3, label="√media y²")
    for nom, S2 in varianzas.items():
        ax.plot(tau, np.sqrt(np.asarray(S2)).mean(axis=0), lw=1.2, label=nom)
    ax.set(xlabel="τ", title=titulo)
    ax.legend(fontsize=8)
    return ax


def nucleos_fgarch(modelo, tau, axes=None, titulo: str = ""):
    """Intercepto δ(τ) y núcleos α(τ, s) y β(τ, s) en la grilla.

    Parámetros
    ----------
    modelo : FGARCH11
        Modelo ajustado.
    tau : array-like (G,)
        Grilla de τ para el eje.
    axes : arreglo de 3 Axes o None, por defecto None
        Ejes (δ, α, β); None crea una figura nueva.
    titulo : str, por defecto ''
        Prefijo de los títulos.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - El modelo debe estar ajustado. No dibuja el núcleo de la exógena.
    - Cada núcleo tiene su propia escala de color, simétrica.
    """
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
    """Persistencia y exponentes de Lyapunov de cada FGARCH finalista.

    Dibuja la persistencia menos 1 (radio espectral del operador medio) y los exponentes "hs" y
    "producto"; estacionario si producto < 0.

    Parámetros
    ----------
    resumen : pd.DataFrame
        El de `pipelines.fgarch.finalistas`.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Debe traer modelo, persistencia, lyapunov_hs y lyapunov_producto; las filas sin este último
      (las referencias) se omiten.
    """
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
    """QLIKE acumulada del modelo menos la de cada rival; bajando = gana el modelo.

    Parámetros
    ----------
    ev : dict
        Evaluación de `pipelines.fgarch.evaluar_varianza`.
    modelo : str
        Modelo de interés.
    rivales : iterable de str
        Rivales; los que no están en `ev` se omiten.
    fechas : array-like de fechas
        Fechas de los días de prueba.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - KeyError si el modelo no está en `ev["perdidas"]`.
    - Una fecha por día de prueba.
    """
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
    """Días de prueba seguidos: observado, pronóstico de media y la banda de cada modelo.

    Parámetros
    ----------
    ev : dict
        Evaluación de `pipelines.fgarch.evaluar_varianza`.
    modelos : iterable de str
        Modelos cuyas bandas se dibujan.
    fechas : array-like de fechas
        Fechas de los días de prueba.
    G : int
        Puntos por día.
    banda : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    dias : int, por defecto 7
        Días seguidos a dibujar.
    desde : int, por defecto 0
        Primer día a dibujar, contado desde el inicio de la prueba.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Lo pedido (modelo, h, banda) debe estar en `ev`; si no, KeyError.
    - Todos los modelos comparten el pronóstico de media; se dibuja el del último.
    """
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
