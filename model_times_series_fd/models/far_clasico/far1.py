"""FAR(1) de Bosq: FPCA truncada y Yule-Walker sobre los scores.

    X_{t+1} - mu = Psi (X_t - mu) + eps_{t+1}

Estimador de Bosq (2000, cap. 8): Psi_n = pi^k D_n C_n~^{-1}, con C_n la covarianza
empirica, D_n la covarianza cruzada a un rezago y C_n~^{-1} la inversa truncada a las k
primeras autofunciones de C_n. En coordenadas (scores xi_j = <X - mu, v_j>) es
A = C_1 diag(lambda)^{-1}, con `metodo="yw"`; `metodo="mco"` regresa xi_{t+1} sobre xi_t.

El truncamiento k tiene tres modos (`criterio`):
  "fijo"       k = p dado.
  "varianza"   menor k cuya proporcion de varianza explicada alcanza `varianza`.
  "prediccion" k que minimiza el RMSE_F de pronostico en validacion hacia adelante.
Todo (mu, autofunciones, Psi, k) sale del tramo de entrenamiento. Las curvas son filas de
una matriz (T, G) sobre la grilla `tau`; las integrales usan `utils.quadrature`.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio
from .seleccion import componentes_por_varianza, resolver_modo, validar_por_prediccion

__all__ = ["FAR1Bosq", "seleccionar_p"]

_P_MAX_PREDICCION = 10


def _curvas(X, G: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != G:
        raise ValueError(f"X debe ser (n, {G}); recibido {X.shape}.")
    return X


class FAR1Bosq:
    """Estimador de Bosq: Psi restringido a las p primeras autofunciones de C_0.

    `p` fija el numero de componentes. Sin `p`, `criterio` elige: "varianza" (por defecto,
    con `varianza` y tope `max_componentes`) o "prediccion" (candidatos 1..max_componentes,
    10 por defecto; `frac_val`, `pliegues` y `h_val` definen la validacion hacia adelante).
    """

    def __init__(self, tau, p: int | None = None, pesos_tau=None, metodo: str = "yw", *,
                 criterio: str | None = None, varianza: float = 0.95,
                 max_componentes: int | None = None, frac_val: float = 0.2,
                 pliegues: int = 1, h_val: int = 1):
        if metodo not in ("yw", "mco"):
            raise ValueError("metodo debe ser 'yw' o 'mco'.")
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.criterio = resolver_modo(p, criterio, "p")
        if self.criterio == "varianza" and not 0 < varianza <= 1:
            raise ValueError("varianza debe estar en (0, 1].")
        if max_componentes is not None and max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        self._p_fijo = None if p is None else int(p)
        self.p = self._p_fijo                            # tras ajustar: el p resuelto
        self.d_ = self.p                                 # componentes (misma interfaz que FARp)
        self.m = 1                                       # rezago maximo
        self.metodo = metodo
        self.varianza, self.max_componentes = float(varianza), max_componentes
        self.frac_val, self.pliegues, self.h_val = float(frac_val), int(pliegues), int(h_val)
        self.mu_ = self.v_ = self.lam_ = self.scores_ = self.A_ = None
        self.seleccion_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FAR1Bosq":
        G = self.tau.size
        X = _curvas(X, G)
        T = X.shape[0]
        tope = min(T - 2, G)
        if tope < 1:
            raise ValueError(f"Muy pocas curvas (T={T}) para ajustar el FAR(1).")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        Z = (X - self.mu_) * raiz_w                      # L2 -> euclidiana
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        p = self._elegir_p(X, s, tope)
        if not 1 <= p <= tope:
            raise ValueError(f"p={p} fuera de [1, {tope}] para T={T}, G={G}.")
        self.p = self.d_ = p
        Vt = Vt[:p]
        signo = np.sign(Vt[np.arange(p), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signo[:, None]                         # signo determinista
        self.var_total_ = float(np.sum(s**2) / T)        # traza de C_0
        self.lam_ = s[:p] ** 2 / T
        self.v_ = Vt / raiz_w                            # autofunciones (p, G)
        self.scores_ = Z @ Vt.T                          # (T, p)
        self.A_ = self._operador(1)
        return self

    def _elegir_p(self, X, s, tope: int) -> int:
        """Resuelve p segun el criterio; deja la informacion de la eleccion en `seleccion_`."""
        if self.criterio == "fijo":
            self.seleccion_ = {"criterio": "fijo", "componentes": self._p_fijo}
            return self._p_fijo
        if self.criterio == "varianza":
            p, acum = componentes_por_varianza(s, self.varianza, self.max_componentes)
            p = min(p, tope)
            self.seleccion_ = {"criterio": "varianza", "varianza": self.varianza,
                               "componentes": p, "varianza_acumulada": acum[:50]}
            return p
        p_max = min(self.max_componentes or _P_MAX_PREDICCION, tope)
        p, errores = validar_por_prediccion(
            X, self.dominio, lambda c: FAR1Bosq(self.dominio, c, None, self.metodo),
            range(1, p_max + 1), self.h_val, "iterado", self.frac_val, self.pliegues)
        self.seleccion_ = {"criterio": "prediccion", "componentes": p, "errores": errores,
                           "h_val": self.h_val, "frac_val": self.frac_val,
                           "pliegues": self.pliegues}
        return p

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
                  metodo: str = "yw", pliegues: int = 1, h: int = 1) -> tuple[int, dict]:
    """Elige p por RMSE_F de pronostico en el final del entrenamiento (sin tocar prueba).

    Devuelve (p, {p: rmse}). Es el modo "prediccion" de `FAR1Bosq` sin reajustar.
    """
    dom = como_dominio(tau, pesos_tau)
    return validar_por_prediccion(
        X, dom, lambda c: FAR1Bosq(dom, c, None, metodo),
        range(1, min(int(p_max), dom.tau.size) + 1), h, "iterado", frac_val, pliegues)
