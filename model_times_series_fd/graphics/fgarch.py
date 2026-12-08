"""Graficos del FAR + FGARCH (reciben el dict de `pipelines.far_fgarch.ajustar_far_fgarch`)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = ["autofunciones_far", "parametros_fgarch", "volatilidad_en_el_tiempo",
           "perfiles_de_volatilidad", "dias_con_banda", "acf_cuadrados", "metricas_varianza"]

_COLORES = {"homocedastica": "C7", "ewma_0.94": "C2", "escalar": "C1", "fgarch": "C3"}


def _sombra_prueba(res, ax):
    ax.axvspan(res["u"][res["n_ent"]], res["u"][-1], color="C3", alpha=0.07, label="prueba")


def autofunciones_far(res, ax=None):
    far, tau = res["far"], res["tau"]
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    ax.plot(tau, far.mu_, c="k", lw=1.2, label="media μ")
    for j in range(far.d_):
        ax.plot(tau, far.autofunciones_[j] * np.sqrt(far.autovalores_[j]), lw=1,
                label=f"√λ{j + 1} v{j + 1}")
    ax.axhline(0, c="gray", lw=0.5)
    ax.set_title(f"FAR: media y autofunciones (p = {far.d_}, "
                 f"{100 * far.proporcion_explicada():.1f} % de varianza)")
    ax.set_xlabel("τ")
    ax.legend(fontsize=7, ncol=2)
    return ax


def parametros_fgarch(res, axes=None):
    """ω(τ), α(τ, s) y β(τ, s) del FGARCH ajustado."""
    m, tau = res["varianzas"]["fgarch"], res["tau"]
    axes = axes if axes is not None else plt.subplots(1, 3, figsize=(15, 4))[1]
    axes[0].plot(tau, m.omega(), c="C3")
    axes[0].set_title("ω(τ)")
    axes[0].set_xlabel("τ")
    for a, K, nom in ((axes[1], m.nucleo_alpha(), "α(τ, s)"), (axes[2], m.nucleo_beta(), "β(τ, s)")):
        im = a.imshow(K, origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap="viridis")
        plt.colorbar(im, ax=a, fraction=0.046)
        a.set_title(nom)
        a.set_xlabel("s")
        a.set_ylabel("τ")
    base = {"bspline": "B-splines", "fourier": "Fourier",
            "fpca": "autofunciones de D_n"}.get(res.get("base"), "base propia")
    axes[0].figure.suptitle(f"FGARCH(1,1), M = {m.M} ({base}), estimador {m.estimador}, "
                            f"persistencia {m.persistencia():.3f}")
    return axes


def volatilidad_en_el_tiempo(res, suavizado: int = 7, ax=None):
    """√ de la media diaria de e² (realizado) contra σ²_{t|t-1} de cada modelo."""
    u, E = res["u"], res["E"]
    ax = ax or plt.subplots(figsize=(14, 4))[1]
    real = pd.Series(np.sqrt(np.mean(E**2, axis=1)), index=u)
    ax.plot(u, real, c="k", lw=0.4, alpha=0.5, label="realizado (día)")
    ax.plot(u, real.rolling(suavizado, min_periods=1).mean(), c="k", lw=1, label=f"realizado, media {suavizado} días")
    for nv in ("ewma_0.94", "fgarch"):
        ax.plot(u, np.sqrt(np.mean(res["s2"][nv], axis=1)), c=_COLORES[nv], lw=1, label=nv)
    _sombra_prueba(res, ax)
    ax.set_yscale("log")
    ax.set_title("volatilidad diaria del residuo del FAR: √ media_τ e² y √ media_τ σ²_{t|t-1}")
    ax.legend(fontsize=8, ncol=3)
    return ax


def perfiles_de_volatilidad(res, ax=None):
    """σ_{t|t-1}(τ) del FGARCH en días tranquilos, medianos y agitados de la prueba."""
    s = np.sqrt(res["s2"]["fgarch"][res["n_ent"]:])
    nivel = s.mean(axis=1)
    q = np.quantile(nivel, [0.1, 0.5, 0.9])
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    for qi, nom, c in zip(q, ("tranquilo (p10)", "mediano (p50)", "agitado (p90)"), ("C0", "C1", "C3")):
        k = int(np.argmin(np.abs(nivel - qi)))
        ax.plot(res["tau"], s[k], c=c, lw=1.2, label=f"{nom}: {res['u'][res['n_ent'] + k].date()}")
    ax.plot(res["tau"], np.sqrt(res["varianzas"]["homocedastica"].s2_), c="k", ls="--", lw=1, label="homocedástica")
    ax.set_xlabel("τ (fracción del día UTC)")
    ax.set_title("perfil intradía de σ_{t|t-1}(τ), FGARCH")
    ax.legend(fontsize=8)
    return ax


def dias_con_banda(res, dias: int = 5, desde: int | None = None, varianzas=("homocedastica", "fgarch"),
                   tipo: str = "puntual", ax=None):
    """Días de prueba seguidos: observado, FAR y la banda con cada modelo de varianza."""
    tau, u, n = res["tau"], res["u"], len(res["origen"])
    if desde is None:                                    # por defecto, alrededor del día más agitado
        desde = int(np.clip(np.argmax(np.abs(res["obs"]).max(axis=1)) - dias // 2, 0, n - dias))
    filas = range(desde, min(desde + dias, n))
    paso = pd.Timedelta("1D")
    t = pd.DatetimeIndex(np.concatenate([u[res["origen"][i] + 1] + tau * paso for i in filas]))
    cat = lambda A: np.concatenate([A[i] for i in filas])
    ax = ax or plt.subplots(figsize=(14, 4))[1]
    for nv in varianzas:
        li, ls = res["bandas"][(nv, tipo)]
        ax.fill_between(t, cat(li), cat(ls), color=_COLORES[nv], alpha=0.2, lw=0, label=f"banda {nv}")
    ax.plot(t, cat(res["obs"]), c="k", lw=0.5, label="observado")
    ax.plot(t, cat(res["pred"]), c="C0", lw=1, label="FAR")
    ax.set_title(f"{len(filas)} días de prueba, banda {tipo} {res['nivel']:.0%}")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    return ax


def _acf(x, rezagos):
    x = np.asarray(x, float) - np.mean(x)
    return np.array([x[k:] @ x[:-k] / (x @ x) for k in range(1, rezagos + 1)])


def acf_cuadrados(res, rezagos: int = 30, ax=None):
    """ACF de la media diaria de e² (residuo del FAR) y de ε² = e²/σ² (residuo del FGARCH)."""
    E, eps = res["E"], res["eps"]
    ax = ax or plt.subplots(figsize=(8, 3.5))[1]
    k = np.arange(1, rezagos + 1)
    ax.bar(k - 0.2, _acf(np.mean(E**2, axis=1), rezagos), 0.4, color="C7", label="media_τ e²")
    ax.bar(k + 0.2, _acf(np.mean(eps**2, axis=1), rezagos), 0.4, color="C3", label="media_τ ε² (FGARCH)")
    ax.axhline(1.96 / np.sqrt(len(E)), c="k", ls="--", lw=0.7)
    ax.axhline(-1.96 / np.sqrt(len(E)), c="k", ls="--", lw=0.7)
    ax.set_xlabel("rezago (días)")
    ax.set_title("autocorrelación de los cuadrados, toda la muestra")
    ax.legend(fontsize=8)
    return ax


def metricas_varianza(res, cols=("picp", "mpiw", "winkler", "qlike"), tipo: str = "puntual", axes=None):
    t = res["tabla"]
    t = t[t.banda == tipo].set_index("varianza")
    axes = axes if axes is not None else plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.2))[1]
    for a, c in zip(axes, cols):
        a.bar(t.index, t[c], color=[_COLORES[v] for v in t.index])
        a.set_title(c)
        a.tick_params(axis="x", labelrotation=30, labelsize=8)
        if c == "picp":
            a.axhline(res["nivel"], c="k", ls="--", lw=0.8)
            a.set_ylim(min(0.8, t[c].min() - 0.02), 1)
        if c == "qlike":
            a.set_ylim(t[c].min() - 0.1 * np.ptp(t[c]) - 1e-9, t[c].max() + 0.1 * np.ptp(t[c]) + 1e-9)
    axes[0].figure.suptitle(f"prueba, banda {tipo}: FAR + varianza")
    return axes
