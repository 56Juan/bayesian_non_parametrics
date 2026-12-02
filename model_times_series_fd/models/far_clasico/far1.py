"""FAR(1) de Bosq: FPCA truncada y Yule-Walker sobre los scores.

    X_{t+1} - mu = Psi (X_t - mu) + eps_{t+1}

Todo (mu, autofunciones, Psi, p) sale del tramo de entrenamiento. Las curvas son
filas de una matriz (T, G) sobre la grilla `tau`; las integrales usan
`utils.quadrature.pesos_normalizados`.
"""

from __future__ import annotations

import numpy as np

from ...fit.metricas import rmse_f
from ...utils.quadrature import como_dominio

__all__ = ["FAR1Bosq", "seleccionar_p"]


def _curvas(X, G: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != G:
        raise ValueError(f"X debe ser (n, {G}); recibido {X.shape}.")
    return X


class FAR1Bosq:
    """Estimador de Bosq: Psi restringido a las p primeras autofunciones de C_0."""

    def __init__(self, tau, p: int, pesos_tau=None, metodo: str = "yw"):
        if metodo not in ("yw", "mco"):
            raise ValueError("metodo debe ser 'yw' o 'mco'.")
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.p = int(p)
        self.d_ = self.p                                 # componentes (misma interfaz que FARp)
        self.m = 1                                       # rezago maximo
        self.metodo = metodo
        self.mu_ = self.v_ = self.lam_ = self.scores_ = self.A_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FAR1Bosq":
        G = self.tau.size
        X = _curvas(X, G)
        T = X.shape[0]
        if not 1 <= self.p <= min(T - 2, G):
            raise ValueError(f"p={self.p} fuera de [1, {min(T - 2, G)}] para T={T}, G={G}.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        Z = (X - self.mu_) * raiz_w                      # L2 -> euclidiana
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        Vt = Vt[: self.p]
        signo = np.sign(Vt[np.arange(self.p), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signo[:, None]                         # signo determinista
        self.var_total_ = float(np.sum(s**2) / T)        # traza de C_0
        self.lam_ = s[: self.p] ** 2 / T
        self.v_ = Vt / raiz_w                            # autofunciones (p, G)
        self.scores_ = Z @ Vt.T                          # (T, p)
        self.A_ = self._operador(1)
        return self

    def _operador(self, h: int) -> np.ndarray:
        """Matriz p x p de Psi_h: xi_{t+h} ~ A xi_t (h=1 es el FAR; h>1, directo)."""
        xi = self.scores_
        if xi.shape[0] <= h:
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        origen, destino = xi[:-h], xi[h:]
        if self.metodo == "yw":
            C_h = destino.T @ origen / origen.shape[0]   # Cov(xi_{t+h}, xi_t)
            return C_h / self.lam_[None, :]              # C_h C_0^{-1}, C_0 diagonal
        B, *_ = np.linalg.lstsq(origen, destino, rcond=None)
        return B.T

    # ---------- coordenadas ----------
    def proyectar(self, X) -> np.ndarray:
        X = _curvas(X, self.tau.size)
        return ((X - self.mu_) * self.w) @ self.v_.T

    def reconstruir(self, xi) -> np.ndarray:
        return self.mu_ + np.atleast_2d(xi) @ self.v_

    # ---------- pronostico ----------
    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """Pronostico de X_{t+h} para cada curva X_t (fila). Usa lo ajustado en entrenamiento."""
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        if modo == "iterado":
            M = np.linalg.matrix_power(self.A_, h)
        elif modo == "directo":
            M = self._operador(h)
        else:
            raise ValueError("modo debe ser 'iterado' o 'directo'.")
        return self.reconstruir(self.proyectar(X) @ M.T)

    def intervalos(self, X, h: int = 1, modo: str = "iterado", nivel: float = 0.95,
                   tipo: str = "puntual", residuos=None):
        """(pred, li, ls) sumando al pronostico cuantiles de los residuos de entrenamiento.

        tipo="puntual": cuantiles por tau (cobertura por punto).
        tipo="simultaneo": pred + m(tau) +- c s(tau), con c el cuantil `nivel` de
        max_tau |e - m| / s sobre las curvas residuales (cobertura de la curva entera).
        `residuos` (n, G) permite calibrar con otros residuos; por defecto, los del
        entrenamiento a horizonte h, que subestiman el error fuera de muestra.
        """
        if not 0 < nivel < 1:
            raise ValueError("nivel debe estar en (0, 1).")
        E = self.residuos(self.X_ent_, h, modo) if residuos is None else _curvas(residuos, self.tau.size)
        pred = self.predecir(X, h, modo)
        a = 1.0 - nivel
        if tipo == "puntual":
            lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0)
        elif tipo == "simultaneo":
            m = E.mean(axis=0)
            s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
            c = np.quantile(np.max(np.abs(E - m) / s, axis=1), nivel)
            lo, hi = m - c * s, m + c * s
        else:
            raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
        return pred, pred + lo, pred + hi

    # ---------- diagnostico ----------
    def residuos(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """eps_{t+h} = X_{t+h} - pronostico desde X_t, sobre una secuencia contigua X."""
        X = _curvas(X, self.tau.size)
        return X[h:] - self.predecir(X[:-h], h, modo)

    def radio_espectral(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.A_))))

    def varianza_explicada(self) -> float:
        return float(self.lam_.sum() / self.var_total_)

    def error_reconstruccion(self, X) -> float:
        """Error L2 relativo de reconstruir X con p componentes."""
        X = _curvas(X, self.tau.size)
        R = X - self.reconstruir(self.proyectar(X))
        num = np.sum(R**2 * self.w, axis=1).sum()
        den = np.sum((X - self.mu_) ** 2 * self.w, axis=1).sum()
        return float(np.sqrt(num / den))


def seleccionar_p(X, tau, p_max: int, frac_val: float = 0.2, pesos_tau=None,
                  metodo: str = "yw") -> tuple[int, dict]:
    """Elige p por RMSE_F a un paso en el final del entrenamiento (sin tocar prueba)."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    n0 = n - max(int(round(frac_val * n)), 2)
    p_max = min(p_max, n0 - 2, X.shape[1])
    if p_max < 1:
        raise ValueError("Entrenamiento insuficiente para seleccionar p.")
    errores = {}
    for p in range(1, p_max + 1):
        m = FAR1Bosq(tau, p, pesos_tau, metodo).ajustar(X[:n0])
        pred = m.predecir(X[n0 - 1 : n - 1])
        errores[p] = rmse_f(X[n0:], pred, tau, pesos_tau)
    return min(errores, key=errores.get), errores
