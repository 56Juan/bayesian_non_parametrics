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
una matriz (T, G) sobre la grilla `tau`; las integrales usan `utils.quadrature`. Los
intervalos vienen del contrato `comun.ModeloFAR`.

Forma comun con Kargin-Onatski y la CCA: Psi = sum_{j<=k} a_j (x) b_j, (a (x) b) g = <g, b> a,
con pesos b_j = v_j / sqrt(lambda_j) (C_0-ortonormales) y cargas a_j = pi^k D_n b_j
(con `metodo="mco"`, a_j sale de la regresion en scores). Tras ajustar: `pesos_` y `cargas_`
(k, G) como funciones de tau, `criterio_` = todos los lambda_j y `nucleo()`.
"""

from __future__ import annotations

import numpy as np

from ....utils.quadrature import como_dominio
from ..comun import ModeloFAR, curvas, validar_por_prediccion
from .seleccion import componentes_por_varianza, resolver_modo

__all__ = ["FAR1Bosq", "seleccionar_p"]

_P_MAX_PREDICCION = 10


class FAR1Bosq(ModeloFAR):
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
        super().__init__(tau, pesos_tau, 1)
        self.criterio = resolver_modo(p, criterio, "p")
        if self.criterio == "varianza" and not 0 < varianza <= 1:
            raise ValueError("varianza debe estar en (0, 1].")
        if max_componentes is not None and max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        self._p_fijo = None if p is None else int(p)
        self.p = self._p_fijo                            # tras ajustar: el p resuelto
        self.d_ = self.p                                 # componentes (misma interfaz que FARp)
        self.metodo = metodo
        self.varianza, self.max_componentes = float(varianza), max_componentes
        self.frac_val, self.pliegues, self.h_val = float(frac_val), int(pliegues), int(h_val)
        self.mu_ = self.v_ = self.lam_ = self.scores_ = self.A_ = None
        self.seleccion_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FAR1Bosq":
        G = self.tau.size
        X = curvas(X, G)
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
        self.criterio_ = s**2 / T                        # todos los lambda_j
        self.lam_ = self.criterio_[:p]
        self.v_ = Vt / raiz_w                            # autofunciones (p, G)
        self.scores_ = Z @ Vt.T                          # (T, p)
        self.A_ = self._operador(1)
        raiz_l = np.sqrt(self.lam_)
        self.pesos_ = self.v_ / raiz_l[:, None]          # b_j = v_j / sqrt(lambda_j)
        self.cargas_ = (self.A_ * raiz_l).T @ self.v_    # a_j = sum_l A_lj sqrt(lambda_j) v_l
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
        X = curvas(X, self.tau.size)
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

    # ---------- diagnostico ----------
    def residuos(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """eps_{t+h} = X_{t+h} - pronostico desde X_t, sobre una secuencia contigua X."""
        X = curvas(X, self.tau.size)
        return X[h:] - self.predecir(X[:-h], h, modo)

    def radio_espectral(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.A_))))

    def varianza_explicada(self) -> float:
        return float(self.lam_.sum() / self.var_total_)

    def proporcion_explicada(self) -> float:
        """sum_{j<=p} lambda_j / sum_j lambda_j (igual a `varianza_explicada`)."""
        return float(self.criterio_[:self.p].sum() / self.criterio_.sum())

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi(tau_i, s_j) en la grilla (G, G): (Psi f)(tau) = int psi(tau, s) f(s) ds."""
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        if rezago not in (None, 1):
            raise ValueError("FAR1Bosq tiene un solo rezago.")
        return self.v_.T @ self.A_ @ self.v_

    def error_reconstruccion(self, X) -> float:
        """Error L2 relativo de reconstruir X con p componentes."""
        X = curvas(X, self.tau.size)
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
