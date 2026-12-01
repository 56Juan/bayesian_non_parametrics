"""
Metricas de evaluacion para predicciones de curvas, una funcion por metrica.

Error puntual: mae_f, rmse_f, linf_medio, linf_max.
Intervalos de prediccion: mpiw, picp, picp_simultaneo, winkler,
winkler_max_medio, winkler_max_glob.

Convencion: X_obs, X_pred, li, ls son (n, G) -n origenes, G puntos de la
grilla `tau`-, y cada funcion devuelve un escalar. Las ventanas se evaluan
cortando las filas: `evaluar(X_obs[s], X_pred[s], tau, li[s], ls[s])`.
"""

from __future__ import annotations

from typing import Dict, Iterator

import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = [
    "METRICAS_A", "METRICAS_B",
    "mae_f", "rmse_f", "linf_medio", "linf_max",
    "mpiw", "picp", "picp_simultaneo",
    "winkler", "winkler_max_medio", "winkler_max_glob",
    "winkler_puntual", "evaluar", "ventanas", "evaluar_ventanas",
]

METRICAS_A = ["mae_f", "rmse_f", "linf_medio", "linf_max"]
METRICAS_B = ["mpiw", "picp", "picp_simultaneo", "winkler",
              "winkler_max_medio", "winkler_max_glob"]


def _2d(a) -> np.ndarray:
    return np.atleast_2d(np.asarray(a, dtype=float))


def _chequear(*arr) -> None:
    if len({a.shape for a in arr}) != 1:
        raise ValueError(f"Formas incompatibles: {[a.shape for a in arr]}.")


def _abs_error(X_obs, X_pred):
    O, P = _2d(X_obs), _2d(X_pred)
    _chequear(O, P)
    return np.abs(P - O)


# ---------------------------------------------------------------- Error puntual

def mae_f(X_obs, X_pred, tau, pesos_tau=None) -> float:
    """Norma L1 del error, promediada sobre los origenes."""
    return float((_abs_error(X_obs, X_pred) @ pesos_normalizados(tau, pesos_tau)).mean())


def rmse_f(X_obs, X_pred, tau, pesos_tau=None) -> float:
    """Raiz del MSE agregado sobre origenes y dominio (no el promedio de RMSE por origen)."""
    E = _abs_error(X_obs, X_pred)
    return float(np.sqrt(((E ** 2) @ pesos_normalizados(tau, pesos_tau)).mean()))


def linf_medio(X_obs, X_pred) -> float:
    """Error maximo por curva, promediado sobre los origenes."""
    return float(_abs_error(X_obs, X_pred).max(axis=1).mean())


def linf_max(X_obs, X_pred) -> float:
    """Peor error de todos los origenes."""
    return float(_abs_error(X_obs, X_pred).max())


# ---------------------------------------------------------------- Intervalos

def winkler_puntual(X_obs, li, ls, nivel: float = 0.95) -> np.ndarray:
    """Interval score elemento a elemento (n, G); menor es mejor."""
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    if np.any(U < L):
        raise ValueError("Hay intervalos con ls < li.")
    a = 1.0 - nivel
    return (U - L) + (2 / a) * np.maximum(L - y, 0) + (2 / a) * np.maximum(y - U, 0)


def mpiw(li, ls, tau, pesos_tau=None) -> float:
    """Ancho medio del intervalo, integrado sobre el dominio."""
    L, U = _2d(li), _2d(ls)
    _chequear(L, U)
    return float(((U - L) @ pesos_normalizados(tau, pesos_tau)).mean())


def picp(X_obs, li, ls) -> float:
    """Cobertura por punto (origen, tau)."""
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    return float(((y >= L) & (y <= U)).mean())


def picp_simultaneo(X_obs, li, ls) -> float:
    """Fraccion de curvas completamente contenidas en la banda."""
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    return float(((y >= L) & (y <= U)).all(axis=1).mean())


def winkler(X_obs, li, ls, tau, nivel: float = 0.95, pesos_tau=None) -> float:
    """Winkler integrado sobre el dominio y promediado sobre los origenes."""
    W = winkler_puntual(X_obs, li, ls, nivel)
    return float((W @ pesos_normalizados(tau, pesos_tau)).mean())


def winkler_max_medio(X_obs, li, ls, nivel: float = 0.95) -> float:
    """Peor punto de Winkler por curva, promediado sobre los origenes."""
    return float(winkler_puntual(X_obs, li, ls, nivel).max(axis=1).mean())


def winkler_max_glob(X_obs, li, ls, nivel: float = 0.95) -> float:
    """Peor punto de Winkler de todos los origenes."""
    return float(winkler_puntual(X_obs, li, ls, nivel).max())


# ------------------------------------------------------------- Interfaz comun

def evaluar(X_obs, X_pred, tau, li=None, ls=None, nivel: float = 0.95,
            pesos_tau=None) -> Dict[str, float]:
    """Las 10 metricas; los intervalos solo si se entregan `li` y `ls`."""
    out = {"mae_f": mae_f(X_obs, X_pred, tau, pesos_tau),
           "rmse_f": rmse_f(X_obs, X_pred, tau, pesos_tau),
           "linf_medio": linf_medio(X_obs, X_pred),
           "linf_max": linf_max(X_obs, X_pred)}
    if li is not None and ls is not None:
        out.update({
            "mpiw": mpiw(li, ls, tau, pesos_tau),
            "picp": picp(X_obs, li, ls),
            "picp_simultaneo": picp_simultaneo(X_obs, li, ls),
            "winkler": winkler(X_obs, li, ls, tau, nivel, pesos_tau),
            "winkler_max_medio": winkler_max_medio(X_obs, li, ls, nivel),
            "winkler_max_glob": winkler_max_glob(X_obs, li, ls, nivel)})
    return out


def ventanas(n: int, w: int, paso: int = 1) -> Iterator[slice]:
    """Slices de `w` origenes consecutivos, cada `paso`."""
    if not 1 <= w <= n:
        raise ValueError(f"w={w} fuera de [1, {n}].")
    for ini in range(0, n - w + 1, paso):
        yield slice(ini, ini + w)


def evaluar_ventanas(X_obs, X_pred, tau, w: int, li=None, ls=None, paso: int = 1,
                     **kw) -> pd.DataFrame:
    """`evaluar` en cada ventana; `t_centro` es el origen central."""
    n = _2d(X_obs).shape[0]
    filas = []
    for s in ventanas(n, w, paso):
        f = evaluar(X_obs[s], X_pred[s], tau,
                    None if li is None else li[s], None if ls is None else ls[s], **kw)
        filas.append({"t_centro": s.start + w // 2, **f})
    return pd.DataFrame(filas)
