"""Diagnosticos de varianza: QLIKE funcional y Ljung-Box (no son metricas de la tesis)."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from ...utils.quadrature import pesos_normalizados

__all__ = ["qlike_f", "ljung_box"]


def qlike_f(Y_obs, S2, tau, pesos_tau=None) -> float:
    """Media sobre t de int (y^2 / sigma^2 + log sigma^2) dtau. Menor es mejor."""
    Y, S2 = np.atleast_2d(Y_obs), np.atleast_2d(S2)
    w = pesos_normalizados(tau, pesos_tau)
    return float(((Y**2 / S2 + np.log(S2)) @ w).mean())


def ljung_box(x, rezagos: int = 10) -> tuple[float, float]:
    """(Q, p-valor) de Ljung-Box sobre una serie escalar."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = x.size
    den = float(x @ x)
    rho = np.array([x[k:] @ x[:-k] / den for k in range(1, rezagos + 1)])
    Q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, rezagos + 1)))
    return float(Q), float(chi2.sf(Q, rezagos))
