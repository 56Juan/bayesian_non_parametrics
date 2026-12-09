"""Base FPCA: media y autofunciones de la covarianza de las curvas de entrenamiento.

Con W = diag(w) los pesos de cuadratura, el operador de covarianza discretizado es
C = (X - mu)^T (X - mu) / n y sus autofunciones resuelven C W v = lambda v. Se obtienen de la
matriz simétrica W^{1/2} C W^{1/2} = U Lambda U^T, con v_k = W^{-1/2} u_k, ortonormales en
<f, g> = sum_g w_g f_g g_g. La curva se reconstruye como mu + sum_{k <= K} <x - mu, v_k> v_k.
No hay GCV: K se fija por la varianza explicada con datos de entrenamiento.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio

__all__ = ["BaseFPCA"]


class BaseFPCA:
    nombre = "fpca"

    def __init__(self, tau, K: int, pesos_tau=None):
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if not 1 <= K <= self.tau.size:
            raise ValueError(f"K debe estar entre 1 y G = {self.tau.size}; recibido {K}.")
        self.K = int(K)

    def ajustar(self, X_ent) -> "BaseFPCA":
        X = np.atleast_2d(np.asarray(X_ent, dtype=float))
        self.mu_ = X.mean(axis=0)
        Xc = X - self.mu_
        r = np.sqrt(self.w)
        lam, U = np.linalg.eigh((Xc * r).T @ (Xc * r) / X.shape[0])
        orden = np.argsort(lam)[::-1]
        self.autovalores_ = np.clip(lam[orden], 0.0, None)
        self.V_ = U[:, orden] / r[:, None]
        self.Phi = self.V_[:, :self.K]
        return self

    def proporcion_varianza(self) -> np.ndarray:
        """Varianza explicada acumulada con 1, 2, ..., G componentes."""
        return np.cumsum(self.autovalores_) / self.autovalores_.sum()

    def coeficientes(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return (X - self.mu_) @ (self.Phi * self.w[:, None])

    def evaluar(self, C) -> np.ndarray:
        return self.mu_ + np.atleast_2d(C) @ self.Phi.T

    def suavizar(self, X) -> np.ndarray:
        return self.evaluar(self.coeficientes(X))

    def error_l2(self, X) -> float:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return float(np.sqrt(np.mean((X - self.suavizar(X)) ** 2 @ self.w)))
