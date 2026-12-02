"""Base de Fourier: 1, sqrt2 cos(2 pi k s), sqrt2 sin(2 pi k s), con K impar.

El periodo es el largo de la grilla mas un paso, P = (b - a) * G / (G - 1): asi el
primer y el ultimo punto no quedan forzados a coincidir. Aun asi la base es
periodica, y una curva que no vuelve a su valor inicial produce error de borde.
"""

from __future__ import annotations

import numpy as np

from ..suavizado import Suavizador

__all__ = ["BaseFourier"]


class BaseFourier(Suavizador):
    nombre = "fourier"

    def __init__(self, tau, K: int, pesos_tau=None):
        t = np.asarray(getattr(tau, "tau", tau), dtype=float)
        if K < 1 or K % 2 == 0:
            raise ValueError("K debe ser impar y >= 1 (constante + pares seno/coseno).")
        G = t.size
        periodo = (t[-1] - t[0]) * G / (G - 1)
        s = (t - t[0]) / periodo
        cols = [np.ones(G)]
        for k in range(1, (K - 1) // 2 + 1):
            cols += [np.sqrt(2) * np.cos(2 * np.pi * k * s), np.sqrt(2) * np.sin(2 * np.pi * k * s)]
        self.periodo = periodo
        super().__init__(tau, np.column_stack(cols), pesos_tau)
