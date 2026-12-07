"""Graficos del experimento rodante (reciben el dict de `pipelines.experimento.ejecutar`)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["dia_pronosticado", "error_relativo_diario", "diagnostico_reajustes", "cobertura_por_ventana",
           "linea_de_tiempo", "resumen_visual", "pronostico_en_secuencia"]


def dia_pronosticado(res, k: int | None = None, h: int = 1, ax=None):
    """Curva observada, pronostico y banda de un dia de prueba (por defecto, el mas marcado)."""
    r, tau = res["por_h"][h], res["tau"]
    if k is None:
        k = int(np.argmax(np.abs(r["FAR"]).max(axis=1)))
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    ax.plot(tau, r["obs"][k], c="gray", lw=0.7, label="observado")
    ax.plot(tau, r["FAR"][k], c="C0", lw=1.3, label="FAR(1)")
    ax.fill_between(tau, r["li"][k], r["ls"][k], color="C0", alpha=0.15, label=f"banda {res['cfg'].nivel:.0%}")
    ax.axhline(0, c="k", lw=0.5)
    ax.set_title(f"{res['u'][r['objetivo'][k]].date()}, h={h}")
    ax.set_xlabel("τ")
    ax.legend(fontsize=8)
    return ax


def error_relativo_diario(res, h: int = 1, suavizado: int = 7, ax=None):
    """Error L2 del dia del FAR y de la media, divididos por el de la curva cero."""
    r = res["por_h"][h]
    fechas = res["u"][r["objetivo"]]
    e0 = (r["obs"] ** 2).mean(axis=1)
    ax = ax or plt.subplots(figsize=(10, 3.5))[1]
    for nom, c in (("FAR", "C0"), ("media", "C2"), ("persistencia", "C1")):
        e = ((r["obs"] - r[nom]) ** 2).mean(axis=1)
        s = pd.Series(e, index=fechas).rolling(suavizado, min_periods=1).sum()
        s0 = pd.Series(e0, index=fechas).rolling(suavizado, min_periods=1).sum()
        ax.plot(fechas, np.sqrt(s / s0), c=c, lw=1.1, label=nom)
    ax.axhline(1, c="k", ls="--", lw=0.8)
    ax.set_title(f"RMSE / RMSE de la curva cero, ventana de {suavizado} días, h={h}")
    ax.legend(fontsize=8)
    return ax


def diagnostico_reajustes(res, axes=None):
    """Radio espectral y n.º de componentes de cada reajuste."""
    d = res["diag"]
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(12, 3))[1]
    axes[0].plot(d.fecha, d.radio_espectral, lw=0.9)
    axes[0].set_title("radio espectral de Ψ̂ en cada reajuste")
    axes[1].plot(d.fecha, d.d, lw=0.9, drawstyle="steps-post")
    axes[1].set_title("componentes / factores")
    return axes


def cobertura_por_ventana(res, h: int = 1, ax=None):
    v = res["ventanas"]
    v = v[(v.modelo == "FAR") & (v.h == h)]
    fechas = res["u"][res["por_h"][h]["objetivo"]][v.t_centro.to_numpy()]
    ax = ax or plt.subplots(figsize=(10, 3))[1]
    ax.plot(fechas, v.picp, label="PICP puntual")
    ax.plot(fechas, v.picp_simultaneo, label="PICP simultánea")
    ax.axhline(res["cfg"].nivel, c="k", ls="--", lw=0.8)
    ax.set_title(f"cobertura en ventanas de {res['cfg'].w} días, h={h}")
    ax.legend(fontsize=8)
    return ax


def _en_secuencia(u, tau, X, filas):
    """Pone las curvas de las filas una tras otra en el tiempo real (inicio de unidad + tau)."""
    filas = list(filas)
    paso = (u[1] - u[0]) if len(u) > 1 else pd.Timedelta("1D")
    inicio = pd.DatetimeIndex(np.repeat(u[filas], len(tau)))
    t = inicio + pd.to_timedelta(np.tile(tau, len(filas)) * (paso / pd.Timedelta("1s")), unit="s")
    return t, np.concatenate([X[i] for i in filas])


def linea_de_tiempo(res, velas, axes=None):
    """Precio del tramo y las curvas en secuencia, marcando la primera ventana y la prueba."""
    cfg, u, tau, X = res["cfg"], res["u"], res["tau"], res["X"]
    ob = res["por_h"][1]["objetivo"]
    fin = u[-1] + (u[1] - u[0])
    axes = axes if axes is not None else plt.subplots(2, 1, figsize=(14, 6), sharex=True)[1]
    precio = velas["close"][u[0]:fin].resample("1h").last()
    axes[0].plot(precio.index, precio.values, lw=0.7, c="k")
    axes[0].set_title("precio (cierre horario) en el tramo del experimento")
    t, x = _en_secuencia(u, tau, X, range(len(u)))
    axes[1].plot(t, x, lw=0.3, c="C0")
    axes[1].axhline(0, c="gray", lw=0.5)
    axes[1].set_title(f"curvas '{cfg.curva}' una tras otra")
    for a in axes:
        a.axvspan(u[0], u[cfg.ventana - 1] + (u[1] - u[0]), color="C0", alpha=0.12)
        a.axvspan(u[ob[0]], u[ob[-1]] + (u[1] - u[0]), color="C3", alpha=0.10)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="C0", alpha=0.3),
                            plt.Rectangle((0, 0), 1, 1, color="C3", alpha=0.3)],
                   labels=[f"primera ventana ({cfg.ventana} unidades): elige hiperparámetros",
                           f"unidades pronosticadas (cada una con las {cfg.ventana} previas)"],
                   loc="upper left", fontsize=8)
    return axes


def resumen_visual(resumenes: dict, nivel: float = 0.95, axes=None):
    """Resumen por curva y horizonte, en 4 paneles.

    (1) diferencia % del RMSE del FAR frente a la curva cero y la media (< 0 = FAR mejor);
    (2) lo mismo frente a la persistencia; (3) dias en que gana a cero; (4) cobertura.
    `resumenes` = {nombre: pipelines.experimento.resumen(res)}.
    """
    axes = axes if axes is not None else plt.subplots(1, 4, figsize=(18, 4))[1]
    series = [(n, h) for n in resumenes for h in resumenes[n].index]
    etiquetas = [f"{n}\nh={h}" for n, h in series]
    k = len(series)
    ancho = 0.8 / k
    for j, (n, h) in enumerate(series):
        s = resumenes[n].loc[h]
        for i, ref in enumerate(["FAR/cero", "FAR/media"]):
            axes[0].bar(i + (j - (k - 1) / 2) * ancho, 100 * (s[ref] - 1), ancho, color=f"C{j}",
                        label=f"{n}, h={h}" if i == 0 else None)
        axes[1].bar(j, 100 * (s["FAR/persistencia"] - 1), color=f"C{j}")
        axes[2].bar(j, s["dias_gana_a_cero"], color=f"C{j}")
        axes[3].bar(j - 0.2, s["picp"], 0.4, color=f"C{j}")
        axes[3].bar(j + 0.2, s["picp_simultaneo"], 0.4, color=f"C{j}", alpha=0.45)
    axes[0].set_xticks([0, 1], ["vs curva cero", "vs media"])
    axes[0].set_title("RMSE del FAR: diferencia % (< 0 = FAR mejor)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_title("vs persistencia: diferencia %")
    axes[2].axhline(0.5, c="k", ls="--", lw=0.8)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("fracción de días en que gana a la curva cero")
    axes[3].axhline(nivel, c="k", ls="--", lw=0.8)
    axes[3].set_ylim(0, 1.05)
    axes[3].set_title("cobertura: puntual (lleno) y simultánea (claro)")
    for a in axes[:2]:
        a.axhline(0, c="k", lw=0.8)
    for a in axes[1:]:
        a.set_xticks(range(k), etiquetas, fontsize=8)
    return axes


def pronostico_en_secuencia(res, dias: int = 10, desde: int | None = None, h: int = 1, ax=None):
    """Observado y pronostico del FAR para `dias` unidades seguidas de la prueba, con la banda."""
    r, u, tau = res["por_h"][h], res["u"], res["tau"]
    n = len(r["objetivo"])
    ini = max(n - dias, 0) if desde is None else desde
    filas = range(ini, min(ini + dias, n))
    obj = r["objetivo"]
    t, _ = _en_secuencia(u[obj], tau, r["obs"], filas)
    cat = lambda k: np.concatenate([r[k][i] for i in filas])
    ax = ax or plt.subplots(figsize=(14, 3.8))[1]
    ax.fill_between(t, cat("li"), cat("ls"), color="C0", alpha=0.18, label=f"banda {res['cfg'].nivel:.0%}")
    ax.plot(t, cat("obs"), c="k", lw=0.6, label="observado")
    ax.plot(t, cat("FAR"), c="C0", lw=1.2, label="FAR")
    ax.plot(t, cat("media"), c="C2", lw=0.8, ls="--", label="media")
    for i in filas:
        ax.axvline(u[obj[i]], c="gray", lw=0.3)
    ax.axhline(0, c="gray", lw=0.5)
    ax.set_title(f"'{res['cfg'].curva}': {len(filas)} unidades de prueba seguidas, h={h}")
    ax.legend(fontsize=8, loc="upper left")
    return ax
