"""Base de los FAR cuyo operador de rango k se estima en la grilla (Kargin-Onatski, CCA).

Coordenadas z_t = (X_t - mu) sqrt(w), en las que el producto L2 es el euclidiano. Con
rezagos, el estado es S_t = [z_{t+1-i}]_{i en rezagos}, apilado en ese orden. Momentos, sólo
con entrenamiento:

    Gamma = sum_t S_t S_t' / n_s          (todos los estados con historia completa)
    F_h   = sum_t z_{t+h} S_t' / (n_s - h)

Con un rezago son Gamma = Z'Z/n y F_1 = Z_{t+1}'Z_t/(n-1): la C_0 y la D de Bosq
(`far_bosq.far1`), con la notación Gamma y F de Kargin y Onatski. Cada método da pesos
B (dim, k) y cargas A (G, k); el operador es Psi = A B' = sum_j a_j (x) b_j y el núcleo en la
grilla, psi(tau_i, s_j) = Psi_ij / (sqrt(w_i) sqrt(w_j)).
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from .interfaz import ModeloFAR, curvas

__all__ = ["FARGrilla", "raiz_inversa", "fijar_signo"]


def raiz_inversa(S, rtol: float = 1e-10) -> np.ndarray:
    """S^{-1/2} de una matriz simétrica semidefinida (`eigh`); seudoinversa bajo rtol * max."""
    e, U = np.linalg.eigh(S)
    util = e > rtol * max(float(e[-1]), 0.0)
    if not util.any():
        raise ValueError("Covarianza nula: no hay variabilidad que usar.")
    return (U[:, util] / np.sqrt(e[util])) @ U[:, util].T


def fijar_signo(V) -> np.ndarray:
    """Columnas de V con su entrada de mayor |.| positiva (signo determinista)."""
    s = np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
    return V * np.where(s == 0, 1.0, s)


class FARGrilla(ModeloFAR):
    """`ModeloFAR` con el operador en la grilla. Tras ajustar: `pesos_` (k, G * nrez),
    `cargas_` (k, G), `criterio_` (de mayor a menor), `direcciones_` (cargas con norma L2
    uno) y `B_` (G * nrez, G), la matriz que lleva el estado (fila) a la curva siguiente: Psi'.
    Las subclases definen `_operador(h, guardar)`.
    """

    def __init__(self, tau, k: int, rezagos, pesos_tau):
        if k < 1:
            raise ValueError("k debe ser >= 1.")
        super().__init__(tau, pesos_tau, rezagos)
        self.k = int(k)
        self.mu_ = self.B_ = None

    # ---------- ajuste ----------
    def ajustar(self, X):
        X = curvas(X, self.tau.size)
        if X.shape[0] <= self.m + 2:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        self._raiz_w = np.sqrt(self.w)
        self._Z = (X - self.mu_) * self._raiz_w
        self.B_ = self._operador(1, guardar=True)
        return self

    @abstractmethod
    def _operador(self, h: int, guardar: bool = False) -> np.ndarray:
        """B (G * nrez, G) del operador a h pasos; con `guardar`, deja pesos, cargas y criterio."""

    def _momentos(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        """(Gamma del estado, F_h), en coordenadas."""
        Z, m = self._Z, self.m
        orig = np.arange(m - 1, Z.shape[0])
        S = np.hstack([Z[orig + 1 - i] for i in self.rezagos_])
        n_s = S.shape[0]
        if n_s - h < 2:
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        return S.T @ S / n_s, Z[m - 1 + h:].T @ S[:n_s - h] / (n_s - h)

    def _guardar(self, Bk, Ak, criterio) -> None:
        raiz = np.tile(self._raiz_w, len(self.rezagos_))
        normas = np.linalg.norm(Ak, axis=0)
        self.d_ = Bk.shape[1]
        self.pesos_ = Bk.T / raiz
        self.cargas_ = Ak.T / self._raiz_w
        self.direcciones_ = self.cargas_ / np.where(normas > 0, normas, 1.0)[:, None]
        self.criterio_ = np.asarray(criterio, dtype=float)

    # ---------- pronostico ----------
    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """(n - m + 1, G), fila k = pronostico desde X[k + m - 1] (ver `ModeloFAR`)."""
        if self.B_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        X = curvas(X, self.tau.size)
        L, G = self.rezagos_, self.tau.size
        S = self._estado((X - self.mu_) * self._raiz_w)
        if modo == "iterado":
            for _ in range(h):
                nuevo = sum(S[:, i - 1] @ self.B_[a * G:(a + 1) * G] for a, i in enumerate(L))
                S = np.concatenate([nuevo[:, None], S[:, :-1]], axis=1)
            z = S[:, 0]
        elif modo == "directo":
            B = self.B_ if h == 1 else self._operador(h)
            z = np.hstack([S[:, i - 1] for i in L]) @ B
        else:
            raise ValueError("modo debe ser 'iterado' o 'directo'.")
        return self.mu_ + z / self._raiz_w

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        G, m = self.tau.size, self.m
        C = np.zeros((G * m, G * m))
        for a, i in enumerate(self.rezagos_):
            C[:G, (i - 1) * G:i * G] = self.B_[a * G:(a + 1) * G].T
        C[G:, :-G] = np.eye(G * (m - 1))
        return float(np.max(np.abs(np.linalg.eigvals(C))))

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi_i(tau, s) en la grilla (G, G) del rezago i (por defecto, el primero de `rezagos_`)."""
        if self.B_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = self.rezagos_[0] if rezago is None else int(rezago)
        if i not in self.rezagos_:
            raise ValueError(f"rezago {i} no esta en {self.rezagos_}.")
        a, G = self.rezagos_.index(i), self.tau.size
        return self.B_[a * G:(a + 1) * G].T / np.outer(self._raiz_w, self._raiz_w)

    def proporcion_explicada(self) -> float:
        """sum_{j<=k} criterio_j / sum_j criterio_j."""
        return float(self.criterio_[:self.d_].sum() / self.criterio_.sum())
