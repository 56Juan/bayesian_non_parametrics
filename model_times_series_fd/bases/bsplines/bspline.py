"""Base de B-splines con nudos interiores equiespaciados (no ortonormal: Gram banda)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from ..suavizado import Suavizador

__all__ = ["BaseBSpline"]


class BaseBSpline(Suavizador):
    nombre = "bspline"

    def __init__(self, tau, K: int, grado: int = 3, pesos_tau=None):
        t = np.asarray(getattr(tau, "tau", tau), dtype=float)
        if K < grado + 1:
            raise ValueError(f"K={K} < grado+1={grado + 1}.")
        a, b = t[0], t[-1]
        interiores = np.linspace(a, b, K - grado + 1)[1:-1]
        nudos = np.r_[[a] * (grado + 1), interiores, [b] * (grado + 1)]
        Phi = BSpline.design_matrix(t, nudos, grado).toarray()
        self.grado, self.nudos = grado, nudos
        super().__init__(tau, Phi, pesos_tau)
