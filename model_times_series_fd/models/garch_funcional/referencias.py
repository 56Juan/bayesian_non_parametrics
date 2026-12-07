"""Referencias de varianza: homocedastica y EWMA por punto (sin estimacion)."""

from __future__ import annotations

import numpy as np

from .base import ModeloVarianza, curvas

__all__ = ["VarianzaConstante", "EWMAFuncional"]


class VarianzaConstante(ModeloVarianza):
    """sigma^2(tau) = media de y^2 en entrenamiento."""

    def ajustar(self, Y) -> "VarianzaConstante":
        Y = curvas(Y, self.tau.size)
        self.s2_ = np.maximum(np.mean(Y**2, axis=0), 1e-300)
        self._calibrar(Y, self.varianza_en_muestra(Y))
        return self

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        return np.broadcast_to(self.s2_, curvas(Y, self.tau.size).shape)

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        return self.varianza_en_muestra(Y).copy()


class EWMAFuncional(ModeloVarianza):
    """RiskMetrics por punto: sigma_t^2 = lam sigma_{t-1}^2 + (1 - lam) y_{t-1}^2."""

    def __init__(self, tau, lam: float = 0.94, pesos_tau=None):
        super().__init__(tau, pesos_tau)
        self.lam = float(lam)

    def ajustar(self, Y) -> "EWMAFuncional":
        Y = curvas(Y, self.tau.size)
        self.s0_ = np.maximum(np.mean(Y**2, axis=0), 1e-300)
        self._calibrar(Y, self.varianza_en_muestra(Y))
        return self

    def _un_paso(self, Y) -> np.ndarray:
        Y = curvas(Y, self.tau.size)
        S = np.empty((Y.shape[0] + 1, Y.shape[1]))
        S[0] = self.s0_
        for t in range(Y.shape[0]):
            S[t + 1] = self.lam * S[t] + (1 - self.lam) * Y[t] ** 2
        return np.maximum(S, 1e-300)

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        return self._un_paso(Y)[:-1]

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        return self._un_paso(Y)[1:]
