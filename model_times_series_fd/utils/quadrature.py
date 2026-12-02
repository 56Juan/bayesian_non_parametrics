"""Cuadratura trapezoidal sobre la grilla del dominio funcional."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["pesos_trapezoidales", "pesos_normalizados", "Dominio", "como_dominio"]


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
    """Pesos del dominio con masa uno; `pesos_tau` pondera regiones de tau.

    `tau` puede ser un `Dominio`, que ya trae su ponderacion (entonces `pesos_tau`
    no se acepta: la ponderacion vive en un solo lugar).
    """
    if isinstance(tau, Dominio):
        if pesos_tau is not None:
            raise ValueError("El Dominio ya incluye pesos_tau; no pasarlo por separado.")
        return tau.w.copy()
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


@dataclass(frozen=True, eq=False)
class Dominio:
    """Grilla y ponderacion juntas: se pasa el mismo objeto a modelos y metricas."""

    tau: np.ndarray
    pesos_tau: np.ndarray | None = None
    w: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        tau = np.asarray(self.tau, dtype=float)
        pt = None if self.pesos_tau is None else np.asarray(self.pesos_tau, dtype=float).ravel()
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "pesos_tau", pt)
        object.__setattr__(self, "w", pesos_normalizados(tau, pt))


def como_dominio(tau, pesos_tau=None) -> Dominio:
    """`tau` (grilla o Dominio) + `pesos_tau` opcional -> Dominio."""
    if isinstance(tau, Dominio):
        if pesos_tau is not None:
            raise ValueError("El Dominio ya incluye pesos_tau; no pasarlo por separado.")
        return tau
    return Dominio(tau, pesos_tau)
