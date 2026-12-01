"""Cuadratura trapezoidal sobre la grilla del dominio funcional."""

from __future__ import annotations

import numpy as np

__all__ = ["pesos_trapezoidales", "pesos_normalizados"]


def pesos_trapezoidales(tau) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError(f"tau debe ser 1D con al menos 2 puntos; recibido {tau.shape}.")
    w = np.empty_like(tau)
    w[1:-1] = (tau[2:] - tau[:-2]) / 2.0
    w[0] = (tau[1] - tau[0]) / 2.0
    w[-1] = (tau[-1] - tau[-2]) / 2.0
    return w


def pesos_normalizados(tau, pesos_tau=None) -> np.ndarray:
    """Pesos del dominio con masa uno; `pesos_tau` pondera regiones de tau."""
    w = pesos_trapezoidales(tau)
    if pesos_tau is not None:
        v = np.asarray(pesos_tau, dtype=float).ravel()
        if v.size != w.size or np.any(v < 0):
            raise ValueError("pesos_tau debe tener un valor no negativo por punto de tau.")
        w = w * v
    masa = float(w.sum())
    if not np.isfinite(masa) or masa <= 0:
        raise ValueError("Los pesos del dominio no suman un valor positivo.")
    return w / masa
