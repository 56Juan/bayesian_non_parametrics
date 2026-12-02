"""FAR con factores predictivos (Kargin y Onatski, 2008, JMVA 99(10)).

En vez de truncar Psi a las direcciones de mayor varianza de X_t (FPCA), busca el
operador de rango k que minimiza el error de prediccion:

    Psi_k = argmin_{rango(Psi) <= k} E || X_{t+1} - mu - Psi (X_t - mu) ||^2.

Estimacion (regresion de rango reducido con ridge): en la metrica L2 de la grilla,
z = (X - mu) sqrt(w). Se ajusta B_alpha = (D'D + lam I)^{-1} D'Y (ridge sobre la
grilla, que regulariza la inversa no acotada de C_0), y se proyecta sobre los k
primeros vectores singulares derechos de los ajustados D B_alpha:
B_k = B_alpha V_k V_k'. Todo sale del entrenamiento.
"""

from __future__ import annotations

import itertools

import numpy as np

from ...fit.metricas import rmse_f
from ...utils.quadrature import como_dominio
from ..far_clasico.far1 import _curvas
from ..far_clasico.far_p import FARp, _lista_rezagos

__all__ = ["FactoresPredictivos", "seleccionar_factores"]


class FactoresPredictivos:
    def __init__(self, tau, k: int = 1, alpha: float = 1e-2, rezagos=1, pesos_tau=None):
        if k < 1:
            raise ValueError("k debe ser >= 1.")
        if alpha < 0:
            raise ValueError("alpha debe ser >= 0.")
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.k, self.alpha = int(k), float(alpha)
        self.rezagos_ = _lista_rezagos(rezagos)
        self.m = max(self.rezagos_)
        self.mu_ = self.B_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FactoresPredictivos":
        X = _curvas(X, self.tau.size)
        if X.shape[0] <= self.m + 2:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        self._raiz_w = np.sqrt(self.w)
        self._Z = (X - self.mu_) * self._raiz_w
        self.B_ = self._rrr(1, guardar=True)
        return self

    def _rrr(self, h: int, guardar: bool = False) -> np.ndarray:
        Z, L, m, G = self._Z, self.rezagos_, self.m, self.tau.size
        origenes = np.arange(m - 1, Z.shape[0] - h)
        if origenes.size < 2:
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        D = np.hstack([Z[origenes + 1 - i] for i in L])
        Y = Z[origenes + h]
        DtD = D.T @ D
        lam = self.alpha * np.trace(DtD) / DtD.shape[0]
        B = np.linalg.solve(DtD + lam * np.eye(DtD.shape[0]), D.T @ Y)
        _, s, Vt = np.linalg.svd(D @ B, full_matrices=False)
        k = min(self.k, Vt.shape[0])
        Vk = Vt[:k].T
        if guardar:
            self.d_ = k
            self.s_ = s
            self.direcciones_ = Vk.T / self._raiz_w        # factores en la salida, (k, G)
            self.pesos_ = (B @ Vk).T                       # combinaciones del pasado, (k, G*nrez)
        return B @ Vk @ Vk.T

    # ---------- pronostico ----------
    _estado = FARp._estado
    residuos = FARp.residuos
    intervalos = FARp.intervalos

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """Igual convencion que FARp: (n - m + 1, G), fila k = pronostico desde X[k + m - 1]."""
        if self.B_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        X = _curvas(X, self.tau.size)
        L, G = self.rezagos_, self.tau.size
        S = self._estado((X - self.mu_) * self._raiz_w)
        if modo == "iterado":
            for _ in range(h):
                nuevo = sum(S[:, i - 1] @ self.B_[a * G:(a + 1) * G] for a, i in enumerate(L))
                S = np.concatenate([nuevo[:, None], S[:, :-1]], axis=1)
            z = S[:, 0]
        elif modo == "directo":
            B = self.B_ if h == 1 else self._rrr(h)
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

    def varianza_explicada(self) -> float:
        """Fraccion de la varianza de los ajustados (lo predecible) que capturan los k factores."""
        return float(np.sum(self.s_[:self.d_] ** 2) / np.sum(self.s_**2))


def seleccionar_factores(X, tau, ks=(1, 2, 3), alphas=(1e-3, 1e-2, 1e-1, 1.0), rezagos=1,
                         frac_val: float = 0.2, pesos_tau=None) -> tuple[dict, dict]:
    """Elige (k, alpha) por RMSE_F a un paso en el final del entrenamiento."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    n0 = n - max(int(round(frac_val * n)), 2)
    m = max(_lista_rezagos(rezagos))
    errores = {}
    for k, a in itertools.product(ks, alphas):
        mod = FactoresPredictivos(tau, k, a, rezagos, pesos_tau).ajustar(X[:n0])
        errores[(k, a)] = rmse_f(X[n0:], mod.predecir(X[n0 - m:n - 1]), tau, pesos_tau)
    k, a = min(errores, key=errores.get)
    return {"k": k, "alpha": a, "rezagos": rezagos}, errores
