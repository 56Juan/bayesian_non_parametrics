"""FAR(p): FPCA con d componentes y VAR sobre los scores, estimado por MCO.

    X_t - mu = sum_{i in rezagos} Psi_i (X_{t-i} - mu) + eps_t

`rezagos` es un entero p (rezagos 1..p) o una lista (p. ej. [1, 7]). El numero de
componentes d sale de `componentes` (entero) o de la proporcion de varianza
`varianza`, siempre sobre el entrenamiento. Las curvas son filas de (T, G).
"""

from __future__ import annotations

import itertools

import numpy as np

from ...fit.metricas import rmse_f
from ...utils.quadrature import como_dominio
from .far1 import _curvas

__all__ = ["FARp", "seleccionar_far_p"]


def _lista_rezagos(rezagos) -> list[int]:
    if isinstance(rezagos, (int, np.integer)):
        L = list(range(1, int(rezagos) + 1))
    else:
        L = sorted({int(i) for i in rezagos})
    if not L or L[0] < 1:
        raise ValueError("rezagos debe ser un entero >= 1 o una lista de enteros >= 1.")
    return L


class FARp:
    def __init__(self, tau, rezagos=1, componentes: int | None = None,
                 varianza: float = 0.95, max_componentes: int | None = None,
                 pesos_tau=None):
        if componentes is None and not 0 < varianza <= 1:
            raise ValueError("varianza debe estar en (0, 1].")
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.rezagos_ = _lista_rezagos(rezagos)
        self.m = max(self.rezagos_)
        self.componentes = componentes
        self.varianza = varianza
        self.max_componentes = max_componentes
        self.mu_ = self.v_ = self.lam_ = self.scores_ = self.A_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FARp":
        G = self.tau.size
        X = _curvas(X, G)
        T, L, m = X.shape[0], self.rezagos_, self.m
        if T <= m + 2:
            raise ValueError(f"Muy pocas curvas (T={T}) para rezago maximo {m}.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        Z = (X - self.mu_) * raiz_w
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        acum = np.cumsum(s**2) / np.sum(s**2)
        if self.componentes is not None:
            d = int(self.componentes)
        else:
            d = int(np.searchsorted(acum, self.varianza - 1e-12)) + 1
        if self.max_componentes is not None:
            d = min(d, int(self.max_componentes))
        d = max(1, min(d, s.size))
        if d * len(L) >= T - m - 1:
            raise ValueError(f"d={d} componentes x {len(L)} rezagos exceden las "
                             f"{T - m} observaciones; bajar componentes o rezagos.")
        Vt = Vt[:d]
        signo = np.sign(Vt[np.arange(d), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signo[:, None]
        self.d_ = d
        self.var_total_ = float(np.sum(s**2) / T)
        self.lam_ = s[:d] ** 2 / T
        self.v_ = Vt / raiz_w
        self.scores_ = Z @ Vt.T
        self.B_ = self._regresion(1)
        self.A_ = {i: self.B_[a * d:(a + 1) * d].T for a, i in enumerate(L)}
        return self

    def _regresion(self, h: int) -> np.ndarray:
        """B (d*k, d): xi_{t+h} ~ [xi_{t+1-i}]_{i in rezagos} @ B, por MCO."""
        xi, L, m = self.scores_, self.rezagos_, self.m
        origenes = np.arange(m - 1, xi.shape[0] - h)
        if origenes.size <= self.d_ * len(L):
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        Z = np.hstack([xi[origenes + 1 - i] for i in L])
        B, *_ = np.linalg.lstsq(Z, xi[origenes + h], rcond=None)
        return B

    # ---------- coordenadas ----------
    def proyectar(self, X) -> np.ndarray:
        X = _curvas(X, self.tau.size)
        return ((X - self.mu_) * self.w) @ self.v_.T

    def reconstruir(self, xi) -> np.ndarray:
        return self.mu_ + np.atleast_2d(xi) @ self.v_

    def _estado(self, xi) -> np.ndarray:
        """(n_orig, m, d): S[k, j] = score del origen k menos j; origenes desde m-1."""
        n, m = xi.shape[0], self.m
        if n < m:
            raise ValueError(f"Se necesitan al menos {m} curvas de historia; recibidas {n}.")
        return np.stack([xi[m - 1 - j:n - j] for j in range(m)], axis=1)

    # ---------- pronostico ----------
    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """Pronostico de X_{origen+h} para cada origen con historia completa.

        X es un bloque contiguo (n, G); devuelve (n - m + 1, G): la fila k pronostica
        la curva h pasos despues de X[k + m - 1], usando solo X[:k + m].
        """
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        L = self.rezagos_
        S = self._estado(self.proyectar(X))
        if modo == "iterado":
            for _ in range(h):
                nuevo = sum(S[:, i - 1] @ self.A_[i].T for i in L)
                S = np.concatenate([nuevo[:, None], S[:, :-1]], axis=1)
            xi_h = S[:, 0]
        elif modo == "directo":
            B = self.B_ if h == 1 else self._regresion(h)
            xi_h = np.hstack([S[:, i - 1] for i in L]) @ B
        else:
            raise ValueError("modo debe ser 'iterado' o 'directo'.")
        return self.reconstruir(xi_h)

    def residuos(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """X_{origen+h} - pronostico, sobre una secuencia contigua X."""
        X = _curvas(X, self.tau.size)
        n_obs = X.shape[0] - self.m + 1 - h
        if n_obs < 1:
            raise ValueError("Secuencia demasiado corta para este h y estos rezagos.")
        return X[self.m - 1 + h:] - self.predecir(X, h, modo)[:n_obs]

    def intervalos(self, X, h: int = 1, modo: str = "iterado", nivel: float = 0.95,
                   tipo: str = "puntual", residuos=None):
        """(pred, li, ls) con cuantiles de los residuos de entrenamiento (ver FAR1Bosq)."""
        if not 0 < nivel < 1:
            raise ValueError("nivel debe estar en (0, 1).")
        E = self.residuos(self.X_ent_, h, modo) if residuos is None else _curvas(residuos, self.tau.size)
        pred = self.predecir(X, h, modo)
        a = 1.0 - nivel
        if tipo == "puntual":
            lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0)
        elif tipo == "simultaneo":
            mu_e = E.mean(axis=0)
            s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
            c = np.quantile(np.max(np.abs(E - mu_e) / s, axis=1), nivel)
            lo, hi = mu_e - c * s, mu_e + c * s
        else:
            raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
        return pred, pred + lo, pred + hi

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        """Radio espectral de la matriz companera (d*m x d*m); debe ser < 1."""
        d, m = self.d_, self.m
        C = np.zeros((d * m, d * m))
        for i, A in self.A_.items():
            C[:d, (i - 1) * d:i * d] = A
        C[d:, :-d] = np.eye(d * (m - 1))
        return float(np.max(np.abs(np.linalg.eigvals(C))))

    def varianza_explicada(self) -> float:
        return float(self.lam_.sum() / self.var_total_)

    def error_reconstruccion(self, X) -> float:
        X = _curvas(X, self.tau.size)
        R = X - self.reconstruir(self.proyectar(X))
        return float(np.sqrt(np.sum(R**2 * self.w) / np.sum((X - self.mu_) ** 2 * self.w)))


def seleccionar_far_p(X, tau, p_max: int, varianzas=(0.90, 0.95, 0.99),
                      frac_val: float = 0.2, pesos_tau=None,
                      max_componentes: int | None = None) -> tuple[dict, dict]:
    """Elige (p, varianza) por RMSE_F a un paso en el final del entrenamiento.

    Devuelve ({'rezagos': p, 'varianza': v, 'componentes': d}, {(p, v): rmse}).
    Las combinaciones que sobreparametrizan se saltan.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    n0 = n - max(int(round(frac_val * n)), 2)
    errores, mejor = {}, None
    for p, v in itertools.product(range(1, p_max + 1), varianzas):
        try:
            m = FARp(tau, p, varianza=v, max_componentes=max_componentes,
                     pesos_tau=pesos_tau).ajustar(X[:n0])
            pred = m.predecir(X[n0 - p:n - 1])
        except ValueError:
            continue
        errores[(p, v)] = rmse_f(X[n0:], pred, tau, pesos_tau)
        if mejor is None or errores[(p, v)] < errores[mejor[0]]:
            mejor = ((p, v), m.d_)
    if mejor is None:
        raise ValueError("Ninguna combinacion es ajustable con este entrenamiento.")
    (p, v), d = mejor
    return {"rezagos": p, "varianza": v, "componentes": d}, errores
