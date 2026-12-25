"""Gráficos de los notebooks por metodología (secciones 1 a 4).

Los de evaluación reciben el dict de `pipelines.etapas.evaluar_modelos`; `unidades` son las
fechas de todas las filas (la prueba empieza en ev["i_ini"]).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["curvas_y_nivel", "perfil_semanal", "error_por_K", "funciones_base",
           "reconstruccion_dias", "error_por_tau", "coeficientes_en_tiempo", "residuos_por_tau",
           "nucleo", "metricas_por_horizonte", "pronostico_en_secuencia", "metrica_en_ventanas",
           "perdida_acumulada"]

DIAS = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")


def curvas_y_nivel(X, tau, unidades, i_ini: int, incompleto=None, n_muestra: int = 40,
                   semilla: int = 0, axes=None):
    """Izquierda: curvas al azar de entrenamiento y prueba con sus medias. Derecha: nivel
    ∫X_t en el tiempo, con la prueba sombreada y los días incompletos marcados."""
    X, u = np.asarray(X, float), pd.DatetimeIndex(unidades)
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(14, 3.8))[1]
    rng = np.random.default_rng(semilla)
    for (a, b), c, nom in (((0, i_ini), "C0", "entrenamiento"), ((i_ini, len(X)), "C1", "prueba")):
        filas = rng.choice(np.arange(a, b), size=min(n_muestra, b - a), replace=False)
        axes[0].plot(tau, X[filas].T, c=c, lw=0.4, alpha=0.35)
        axes[0].plot(tau, X[a:b].mean(axis=0), c=c, lw=2, label=f"media de {nom}")
    axes[0].set(xlabel="τ", title="curvas al azar y medias")
    axes[0].legend(fontsize=8)
    nivel = X @ pesos_normalizados(tau)
    axes[1].plot(u, nivel, lw=0.6, c="k")
    axes[1].axvspan(u[i_ini], u[-1], color="C1", alpha=0.12, label="prueba")
    if incompleto is not None and np.any(incompleto):
        inc = np.asarray(incompleto, bool)
        axes[1].plot(u[inc], nivel[inc], "x", c="C3", ms=5, label=f"incompletos ({inc.sum()})")
    axes[1].set_title("nivel ∫X_t(τ)dτ")
    axes[1].legend(fontsize=8)
    return axes


def perfil_semanal(X, tau, unidades, i_ini: int, ax=None):
    """Curva media de entrenamiento de cada día de la semana (la que resta `_dsem`)."""
    X, dia = np.asarray(X, float)[:i_ini], pd.DatetimeIndex(unidades)[:i_ini].dayofweek
    ax = ax or plt.subplots(figsize=(6, 3.8))[1]
    colores = plt.cm.viridis(np.linspace(0, 0.9, 7))
    for d in range(7):
        if np.any(dia == d):
            ax.plot(tau, X[dia == d].mean(axis=0), c=colores[d], lw=1.4, label=DIAS[d])
    ax.set(xlabel="τ", title="media de entrenamiento por día de la semana")
    ax.legend(fontsize=8, ncol=2)
    return ax


def error_por_K(tabla: pd.DataFrame, columna: str = "error_l2", ax=None):
    """Error de reconstrucción (`comparar_bases`) contra K, una línea por base."""
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    for base, t in tabla.groupby("base", sort=False):
        ax.plot(t["K"], t[columna], "o-", ms=3, label=base)
    ax.set(xlabel="K (coeficientes por curva)", ylabel=columna, yscale="log",
           title=f"reconstrucción: {columna}")
    ax.legend(fontsize=8)
    return ax


def funciones_base(base, n_max: int = 30, ax=None):
    """Funciones de la base evaluadas en la grilla (las primeras `n_max`)."""
    Phi = base.Phi[:, :n_max]
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    ax.plot(base.tau, Phi, lw=1)
    ax.axhline(0, c="gray", lw=0.5)
    extra = f", primeras {n_max}" if base.K > n_max else ""
    ax.set(xlabel="τ", title=f"funciones de la base {base.nombre} (K = {base.K}{extra})")
    return ax


def _rmse_por_tau(E) -> np.ndarray:
    return np.sqrt(np.nanmean(np.asarray(E, float) ** 2, axis=0))


def error_por_tau(errores: dict, tau, ax=None, titulo: str = "error por τ"):
    """sqrt(media sobre días de e_t(τ)²) para cada τ; `errores` = {etiqueta: E (días, G)}."""
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    for nom, E in errores.items():
        ax.plot(tau, _rmse_por_tau(E), lw=1.3, label=nom)
    ax.set(xlabel="τ", ylabel="RMSE por τ", title=titulo)
    ax.legend(fontsize=8)
    return ax


def reconstruccion_dias(X, Xs, tau, unidades, i_ini: int, incompleto=None, axes=None):
    """Tres días de prueba: error L2 de reconstrucción mediano, el peor y (si hay) un día
    con puntos imputados. Puntos = curva; línea = representación."""
    X, Xs, u = np.asarray(X, float), np.asarray(Xs, float), pd.DatetimeIndex(unidades)
    e = np.sqrt((X[i_ini:] - Xs[i_ini:]) ** 2 @ pesos_normalizados(tau))
    orden = np.argsort(e)
    filas = {"mediano": orden[len(e) // 2], "peor": orden[-1]}
    if incompleto is not None and np.any(np.asarray(incompleto, bool)[i_ini:]):
        inc = np.flatnonzero(np.asarray(incompleto, bool)[i_ini:])
        filas["imputado (peor)"] = inc[np.argmax(e[inc])]
    axes = axes if axes is not None else plt.subplots(1, len(filas), figsize=(5 * len(filas), 3.6))[1]
    for ax, (nom, j) in zip(np.atleast_1d(axes), filas.items()):
        ax.plot(tau, X[i_ini + j], "o", ms=3, c="k", label="curva")
        ax.plot(tau, Xs[i_ini + j], c="C3", lw=1.6, label="representación")
        ax.set(xlabel="τ", title=f"{nom}: {u[i_ini + j]:%Y-%m-%d}, L2 = {e[j]:.3g}")
        ax.legend(fontsize=8)
    return axes


def coeficientes_en_tiempo(C, unidades, i_ini: int, n_max: int = 40, ax=None):
    """Mapa de calor día × coeficiente (estandarizado con el entrenamiento); línea = corte."""
    C = np.asarray(C, float)[:, :n_max]
    m, s = C[:i_ini].mean(axis=0), C[:i_ini].std(axis=0)
    Z = (C - m) / np.where(s > 0, s, 1.0)
    u = pd.DatetimeIndex(unidades)
    ax = ax or plt.subplots(figsize=(12, 3.8))[1]
    im = ax.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                   extent=(0, len(u), C.shape[1] - 0.5, -0.5))
    ax.axvline(i_ini, c="k", lw=1)
    marcas = np.linspace(0, len(u) - 1, 6).astype(int)
    ax.set_xticks(marcas, [f"{u[k]:%Y-%m}" for k in marcas])
    ax.set(ylabel="coeficiente", title="coeficientes en el tiempo (z de entrenamiento); línea = corte")
    ax.figure.colorbar(im, ax=ax, shrink=0.85)
    return ax


def residuos_por_tau(R, tau, rezagos=(1, 7), axes=None):
    """Residuos (días, G): desviación estándar por τ (izq.) y autocorrelación por τ a los
    `rezagos` (der.); bandas ±1.96/sqrt(n) de ruido blanco."""
    R = np.asarray(R, float)
    R = R[~np.isnan(R).any(axis=1)]
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(12, 3.6))[1]
    axes[0].plot(tau, R.std(axis=0), c="k", lw=1.3)
    axes[0].set(xlabel="τ", title="desviación estándar del residuo por τ")
    Rc = R - R.mean(axis=0)
    for k in rezagos:
        rho = (Rc[k:] * Rc[:-k]).sum(axis=0) / (Rc ** 2).sum(axis=0)
        axes[1].plot(tau, rho, lw=1.3, label=f"rezago {k}")
    lim = 1.96 / np.sqrt(len(R))
    axes[1].axhspan(-lim, lim, color="gray", alpha=0.2)
    axes[1].axhline(0, c="k", lw=0.5)
    axes[1].set(xlabel="τ", title="autocorrelación del residuo por τ")
    axes[1].legend(fontsize=8)
    return axes


def nucleo(modelo, rezago: int | None = None, ax=None, titulo: str | None = None,
           ponderar: bool = False):
    """ψ(τ, s) del rezago en la grilla: fila τ (curva pronosticada), columna s (curva de hoy).

    Con `ponderar`, ψ(τ, s) w(s) / w̄: el peso de X(s) en el pronóstico por paso medio de la
    grilla. En los estimadores en la grilla (KO, CCA) ese peso es suave y ψ sale doble en las
    columnas de los bordes, donde el peso trapezoidal es la mitad.
    """
    P = modelo.nucleo(rezago)
    if ponderar:
        P = P * modelo.w / modelo.w.mean()
    tau = modelo.tau
    ax = ax or plt.subplots(figsize=(4.6, 4))[1]
    v = np.abs(P).max() or 1.0
    im = ax.imshow(P, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto",
                   extent=(tau[0], tau[-1], tau[0], tau[-1]))
    ax.figure.colorbar(im, ax=ax, shrink=0.85)
    nombre = "ψ(τ, s) w(s)/w̄" if ponderar else "ψ(τ, s)"
    ax.set(xlabel="s (hoy)", ylabel="τ (pronóstico)",
           title=titulo or f"{nombre}, rezago {rezago or modelo.rezagos_[0]}")
    return ax


def metricas_por_horizonte(ev: dict, metrica: str = "rmse_f", relativo_a: str = "persistencia",
                           banda: str = "puntual", ax=None):
    """Métrica de cada modelo dividida por la de `relativo_a`, barras por h; < 1 mejor."""
    t = ev["tabla"][ev["tabla"]["banda"] == banda].copy()
    ref = t[t["modelo"] == relativo_a].groupby("h")[metrica].first()
    t["rel"] = t[metrica] / ref.reindex(t["h"]).to_numpy()
    piv = t.pivot_table(index="modelo", columns="h", values="rel", sort=False)
    ax = ax or plt.subplots(figsize=(max(7, 0.6 * len(piv)), 3.8))[1]
    ancho = 0.8 / piv.shape[1]
    for j, h in enumerate(piv.columns):
        ax.bar(np.arange(len(piv)) + (j - (piv.shape[1] - 1) / 2) * ancho, piv[h], ancho, label=f"h={h}")
    ax.axhline(1, c="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(piv)), piv.index, rotation=60, ha="right", fontsize=8)
    ax.set_title(f"{metrica} / {metrica} de {relativo_a} (banda {banda}); < 1 es mejor")
    ax.legend(fontsize=8)
    return ax


def pronostico_en_secuencia(ev: dict, modelo: str, unidades, tau, h: int = 1,
                            banda: str = "puntual", dias: int = 7, desde: int = 0, ax=None):
    """`dias` días de prueba seguidos: observado, pronóstico y banda."""
    pred, li, ls = ev["pronosticos"][(modelo, h, banda)]
    obs, G = ev["obs"], len(tau)
    s = slice(desde, desde + dias)
    x = np.arange(obs[s].size)
    ax = ax or plt.subplots(figsize=(12, 3.6))[1]
    ax.plot(x, obs[s].ravel(), c="k", lw=0.9, label="observado")
    ax.plot(x, pred[s].ravel(), c="C0", lw=1.2, label=modelo)
    ax.fill_between(x, li[s].ravel(), ls[s].ravel(), color="C0", alpha=0.18, label=f"banda {banda}")
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:][s]
    for k in range(1, len(fechas)):
        ax.axvline(k * G - 0.5, c="gray", lw=0.4)
    ax.set_xticks(np.arange(len(fechas)) * G + G / 2, [f.strftime("%Y-%m-%d") for f in fechas], fontsize=8)
    ax.set_title(f"pronóstico a h={h}, días de prueba seguidos")
    ax.legend(fontsize=8, ncol=3)
    return ax


def metrica_en_ventanas(ev: dict, modelos, unidades, metrica: str = "rmse_f", h: int = 1,
                        banda: str = "puntual", ax=None):
    """Métrica en ventanas móviles de la prueba (centro de la ventana en el eje x)."""
    v = ev["ventanas"]
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:]
    ax = ax or plt.subplots(figsize=(12, 3.4))[1]
    for nom in modelos:
        t = v[(v["modelo"] == nom) & (v["h"] == h) & (v["banda"] == banda)]
        ax.plot(fechas[t["t_centro"].to_numpy()], t[metrica], lw=1, label=nom)
    ax.set_title(f"{metrica} en ventanas móviles, h={h}, banda {banda}")
    ax.legend(fontsize=8, ncol=4)
    return ax


def perdida_acumulada(ev: dict, modelo: str, rivales, unidades, h: int = 1, ax=None):
    """Σ (||e_t||² del modelo − del rival) en la prueba; bajando = gana el modelo."""
    P = ev["perdidas"]
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:]
    L = P[(modelo, h)]
    ax = ax or plt.subplots(figsize=(12, 3.4))[1]
    for riv in rivales:
        L2 = P.get((riv, h))
        if L2 is not None:
            ax.plot(fechas, np.cumsum(L - L2), lw=1, label=riv)
    ax.axhline(0, c="k", lw=0.6)
    ax.set_title(f"pérdida acumulada de {modelo} menos la del rival, h={h}; < 0 gana {modelo}")
    ax.legend(fontsize=8, ncol=4)
    return ax
