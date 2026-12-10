


"""Suavizado por minimos cuadrados en una base, con la metrica L2 de la cuadratura.

Cada curva se ajusta por separado: c = argmin ||x - Phi c||^2_w, con w los pesos de
`utils.quadrature`. Como cada dia se suaviza solo con sus propios puntos, no hay
look-ahead entre dias; lo unico que se elige con datos es K, y eso va con
entrenamiento (`elegir_K`).
"""

from __future__ import annotations

import numpy as np

from ..utils.quadrature import como_dominio

__all__ = ["Suavizador", "elegir_K"]


class Suavizador:
    """Base evaluada en la grilla, Phi (G, K). Subclases: BaseBSpline, BaseFourier."""

    nombre = "base"

    def __init__(self, tau, Phi, pesos_tau=None):
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        Phi = np.asarray(Phi, dtype=float)
        if Phi.ndim != 2 or Phi.shape[0] != self.tau.size:
            raise ValueError(f"Phi debe ser ({self.tau.size}, K); recibido {Phi.shape}.")
        if Phi.shape[1] > self.tau.size:
            raise ValueError("K no puede superar el numero de puntos de la grilla.")
        self.Phi = Phi
        self.gram_ = Phi.T @ (Phi * self.w[:, None])          # <phi_j, phi_k>
        self._proy = np.linalg.solve(self.gram_, Phi.T * self.w)  # (K, G)

    @property
    def K(self) -> int:
        return self.Phi.shape[1]

    def coeficientes(self, X) -> np.ndarray:
        return np.atleast_2d(np.asarray(X, dtype=float)) @ self._proy.T

    def evaluar(self, C) -> np.ndarray:
        return np.atleast_2d(C) @ self.Phi.T

    def suavizar(self, X) -> np.ndarray:
        return self.evaluar(self.coeficientes(X))

    def gcv(self, X) -> float:
        """GCV promedio: ||x - Hx||^2_w / (1 - K/G)^2. Es infinito si K = G (interpola)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        G = self.tau.size
        if self.K >= G:
            return float("inf")
        R = X - self.suavizar(X)
        return float(np.mean(R**2 @ self.w) / (1 - self.K / G) ** 2)

    def error_l2(self, X) -> float:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return float(np.sqrt(np.mean((X - self.suavizar(X)) ** 2 @ self.w)))


def elegir_K(X_ent, fabrica, candidatos) -> tuple[int, dict]:
    """K que minimiza el GCV sobre las curvas de entrenamiento.

    `fabrica(K)` devuelve un Suavizador; los K invalidos para esa base se saltan.
    """
    tabla = {}
    for K in candidatos:
        try:
            tabla[K] = fabrica(K).gcv(X_ent)
        except ValueError:
            continue
    if not tabla:
        raise ValueError("Ningun K candidato es valido para esta base y grilla.")
    return min(tabla, key=tabla.get), tabla
