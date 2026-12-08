"""FAR(p): FPCA con d componentes y VAR sobre los scores, estimado por MCO.

    X_t - mu = sum_{i in rezagos} Psi_i (X_{t-i} - mu) + eps_t

`rezagos` es un entero p (rezagos 1..p) o una lista (p. ej. [1, 7]). El numero de
componentes d tiene tres modos (`criterio`), siempre sobre el entrenamiento:
  "fijo"       d = `componentes`.
  "varianza"   menor d cuya proporcion de varianza explicada alcanza `varianza`.
  "prediccion" d que minimiza el RMSE_F de pronostico en validacion hacia adelante
               (candidatos 1..max_componentes, 10 por defecto).
Las curvas son filas de (T, G).

Residuos e intervalos vienen del contrato `comun.ModeloFAR`.

Forma comun (ver `far1`): con el estado apilado S_t = [X_{t+1-i} - mu]_{i en rezagos},
Psi = sum a_j (x) b_j con un par por (rezago, componente): b = v_j / sqrt(lambda_j) en el
bloque del rezago y a = sum_l A_i[l, j] sqrt(lambda_j) v_l. `pesos_` es (d * nrez, G * nrez),
con los bloques en el orden de `rezagos_`; `cargas_` es (d * nrez, G).
"""

from __future__ import annotations

import itertools

import numpy as np

from ....utils.quadrature import como_dominio
from ..comun import ModeloFAR, bloques_de_validacion, curvas, validar_por_prediccion
from .seleccion import componentes_por_varianza, resolver_modo

__all__ = ["FARp", "seleccionar_far_p"]

_D_MAX_PREDICCION = 10


class FARp(ModeloFAR):
    def __init__(self, tau, rezagos=1, componentes: int | None = None,
                 varianza: float = 0.95, max_componentes: int | None = None,
                 pesos_tau=None, *, criterio: str | None = None, frac_val: float = 0.2,
                 pliegues: int = 1, h_val: int = 1):
        self.criterio = resolver_modo(componentes, criterio, "componentes")
        if self.criterio == "varianza" and not 0 < varianza <= 1:
            raise ValueError("varianza debe estar en (0, 1].")
        if max_componentes is not None and max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        super().__init__(tau, pesos_tau, rezagos)
        self.componentes = componentes
        self.varianza = varianza
        self.max_componentes = max_componentes
        self.frac_val, self.pliegues, self.h_val = float(frac_val), int(pliegues), int(h_val)
        self.mu_ = self.v_ = self.lam_ = self.scores_ = self.A_ = None
        self.seleccion_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FARp":
        G = self.tau.size
        X = curvas(X, G)
        T, L, m = X.shape[0], self.rezagos_, self.m
        if T <= m + 2:
            raise ValueError(f"Muy pocas curvas (T={T}) para rezago maximo {m}.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        Z = (X - self.mu_) * raiz_w
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        d = max(1, min(self._elegir_d(X, s), s.size))
        if d * len(L) >= T - m - 1:
            raise ValueError(f"d={d} componentes x {len(L)} rezagos exceden las "
                             f"{T - m} observaciones; bajar componentes o rezagos.")
        self.seleccion_["componentes"] = d
        Vt = Vt[:d]
        signo = np.sign(Vt[np.arange(d), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signo[:, None]
        self.d_ = d
        self.var_total_ = float(np.sum(s**2) / T)
        self.criterio_ = s**2 / T                        # todos los lambda_j
        self.lam_ = self.criterio_[:d]
        self.v_ = Vt / raiz_w
        self.scores_ = Z @ Vt.T
        self.B_ = self._regresion(1)
        self.A_ = {i: self.B_[a * d:(a + 1) * d].T for a, i in enumerate(L)}
        raiz_l = np.sqrt(self.lam_)
        self.pesos_ = np.zeros((d * len(L), G * len(L)))
        self.cargas_ = np.empty((d * len(L), G))
        for a, i in enumerate(L):
            self.pesos_[a * d:(a + 1) * d, a * G:(a + 1) * G] = self.v_ / raiz_l[:, None]
            self.cargas_[a * d:(a + 1) * d] = (self.A_[i] * raiz_l).T @ self.v_
        return self

    def _elegir_d(self, X, s) -> int:
        """Resuelve d segun el criterio; deja la informacion de la eleccion en `seleccion_`."""
        tope = self.max_componentes
        if self.criterio == "fijo":
            d = int(self.componentes)
            self.seleccion_ = {"criterio": "fijo"}
        elif self.criterio == "varianza":
            d, acum = componentes_por_varianza(s, self.varianza)
            self.seleccion_ = {"criterio": "varianza", "varianza": self.varianza,
                               "varianza_acumulada": acum[:50]}
        else:
            d, errores = validar_por_prediccion(
                X, self.dominio, lambda c: FARp(self.dominio, self.rezagos_, componentes=c),
                range(1, (tope or _D_MAX_PREDICCION) + 1), self.h_val, "iterado",
                self.frac_val, self.pliegues)
            self.seleccion_ = {"criterio": "prediccion", "errores": errores,
                               "h_val": self.h_val, "frac_val": self.frac_val,
                               "pliegues": self.pliegues}
            return d
        return d if tope is None else min(d, int(tope))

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
        X = curvas(X, self.tau.size)
        return ((X - self.mu_) * self.w) @ self.v_.T

    def reconstruir(self, xi) -> np.ndarray:
        return self.mu_ + np.atleast_2d(xi) @ self.v_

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

    def proporcion_explicada(self) -> float:
        """sum_{j<=d} lambda_j / sum_j lambda_j (igual a `varianza_explicada`)."""
        return float(self.criterio_[:self.d_].sum() / self.criterio_.sum())

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi_i(tau, s) en la grilla (G, G) del rezago i (por defecto, el primero de `rezagos_`)."""
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = self.rezagos_[0] if rezago is None else int(rezago)
        if i not in self.A_:
            raise ValueError(f"rezago {i} no esta en {self.rezagos_}.")
        return self.v_.T @ self.A_[i] @ self.v_

    def error_reconstruccion(self, X) -> float:
        X = curvas(X, self.tau.size)
        R = X - self.reconstruir(self.proyectar(X))
        return float(np.sqrt(np.sum(R**2 * self.w) / np.sum((X - self.mu_) ** 2 * self.w)))


def seleccionar_far_p(X, tau, p_max: int, varianzas=(0.90, 0.95, 0.99),
                      frac_val: float = 0.2, pesos_tau=None,
                      max_componentes: int | None = None, pliegues: int = 1,
                      h: int = 1) -> tuple[dict, dict]:
    """Elige (p, varianza) por RMSE_F de pronostico en el final del entrenamiento.

    Devuelve ({'rezagos': p, 'varianza': v, 'componentes': d}, {(p, v): rmse}), con d el
    numero de componentes de esa combinacion ajustada con el primer tramo de entrenamiento.
    Las combinaciones que sobreparametrizan se saltan.
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    candidatos = list(itertools.product(range(1, int(p_max) + 1), varianzas))
    (p, v), errores = validar_por_prediccion(
        X, dom, lambda c: FARp(dom, c[0], varianza=c[1], max_componentes=max_componentes),
        candidatos, h, "iterado", frac_val, pliegues)
    a0 = bloques_de_validacion(X.shape[0], frac_val, pliegues)[0][0]
    d = FARp(dom, p, varianza=v, max_componentes=max_componentes).ajustar(X[:a0]).d_
    return {"rezagos": p, "varianza": v, "componentes": d}, errores
