"""Interfaz comun de los modelos de varianza condicional funcional.

Todo modelo entrega sigma^2_{t+h | t}(tau) con informacion hasta t y bandas
0 + sigma * cuantiles de eps = y / sigma, calibrados en entrenamiento.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio

__all__ = ["ModeloVarianza", "curvas"]


def curvas(Y, G: int) -> np.ndarray:
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[None, :]
    if Y.ndim != 2 or Y.shape[1] != G:
        raise ValueError(f"Y debe ser (n, {G}); recibido {Y.shape}.")
    return Y


class ModeloVarianza:
    def __init__(self, tau, pesos_tau=None):
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        self.E_ent_ = None

    # ---------- a implementar ----------
    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        """Fila t: sigma^2_{t+h | t} (G,), con informacion Y[0..t] (y Z[0..t])."""
        raise NotImplementedError

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        """Fila t: sigma^2_{t | t-1}; la primera usa el arranque del modelo."""
        raise NotImplementedError

    # ---------- comun ----------
    def _calibrar(self, Y, S2) -> None:
        self.E_ent_ = Y / np.sqrt(S2)

    def intervalos(self, Y, h: int = 1, nivel: float = 0.95, tipo: str = "puntual", Z=None):
        """(pred, li, ls) para Y_{t+h} desde cada fila t; pred = 0 (media nula).

        Cuantiles de los eps de entrenamiento a un paso; para h > 1 es una aproximacion.
        tipo="simultaneo": m(tau) +- c s(tau), c el cuantil `nivel` de max_tau |eps - m| / s.
        """
        if self.E_ent_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir intervalos.")
        if not 0 < nivel < 1:
            raise ValueError("nivel debe estar en (0, 1).")
        sd = np.sqrt(self.pronostico_varianza(Y, h, Z))
        E, a = self.E_ent_, 1.0 - nivel
        if tipo == "puntual":
            lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0)
        elif tipo == "simultaneo":
            m = E.mean(axis=0)
            s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
            c = np.quantile(np.max(np.abs(E - m) / s, axis=1), nivel)
            lo, hi = m - c * s, m + c * s
        else:
            raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
        return np.zeros_like(sd), sd * lo, sd * hi
