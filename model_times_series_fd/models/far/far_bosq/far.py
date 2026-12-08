"""FAR de Bosq: FPCA truncada a d componentes y autorregresión sobre los scores.

    X_t - mu = sum_{i in rezagos} Psi_i (X_{t-i} - mu) + eps_t

Scores xi_j = <X - mu, v_j>, con v_j las autofunciones de la covarianza C_0 de entrenamiento.
El estimador del operador lo fijan los rezagos (no es un parámetro):

* `rezagos == [1]`: Yule-Walker, el estimador de Bosq (2000, cap. 8) Psi = pi^d D_n C_n~^{-1};
  en scores A = C_1 Lambda^{-1}. Directo a h pasos: A_h = C_h Lambda^{-1}.
* más rezagos: MCO de xi_t sobre los scores apilados [xi_{t-i}]; directo, MCO a h pasos.

`componentes` fija el truncamiento:
  int            d fijo.
  float (0, 1]   menor d cuya proporción de varianza explicada alcanza ese valor.
  "prediccion"   d que minimiza el RMSE_F en validación hacia adelante (`frac_val`, `pliegues`,
                 `h_val`), candidatos 1..max_componentes (G por defecto); empate: gana el menor.
Todo (mu, autofunciones, Psi, d) sale del entrenamiento. Residuos e intervalos vienen de
`comun.ModeloFAR`.

Forma común con KO y CCA: Psi = sum a_j (x) b_j, un par por (rezago, componente), con
b = v_j / sqrt(lambda_j) en el bloque del rezago y a = sum_l A_i[l, j] sqrt(lambda_j) v_l.
`pesos_` es (d * nrez, G * nrez), con los bloques en el orden de `rezagos_`; `cargas_`,
(d * nrez, G). `importancia_` = `autovalores_` = todos los lambda_j.
"""

from __future__ import annotations

import numpy as np

from ..comun import ModeloFAR, bloques_de_validacion, curvas, seleccionar_por_validacion
from .seleccion import componentes_por_varianza

__all__ = ["FARBosq", "ajustar_bosq"]


def _criterio(componentes) -> str:
    """'fijo', 'varianza' o 'prediccion' según el tipo de `componentes`."""
    if isinstance(componentes, str):
        if componentes != "prediccion":
            raise ValueError(f"componentes de texto sólo puede ser 'prediccion'; recibido {componentes!r}.")
        return "prediccion"
    if isinstance(componentes, (bool, np.bool_)):
        raise ValueError("componentes debe ser int, float en (0, 1] o 'prediccion'.")
    if isinstance(componentes, (int, np.integer)):
        if componentes < 1:
            raise ValueError("componentes debe ser >= 1.")
        return "fijo"
    if isinstance(componentes, (float, np.floating)):
        if not 0 < componentes <= 1:
            raise ValueError("La proporción de varianza debe estar en (0, 1].")
        return "varianza"
    raise ValueError("componentes debe ser int, float en (0, 1] o 'prediccion'.")


class FARBosq(ModeloFAR):
    """FAR de Bosq con FPCA truncada; un rezago (Yule-Walker) o varios (MCO).

    Propio, además de la interfaz común: `autofunciones_` (d, G), `autovalores_` (todos los
    lambda_j), `scores_` (T, d), `A_` = {rezago: (d, d)}, `estimador_` ("yule_walker" o
    "mco"), `error_reconstruccion_` (L2 relativo en entrenamiento), `condicion_` =
    lambda_1 / lambda_d, `predecir_scores`, `proyectar` y `reconstruir`.
    """

    metodo = "bosq"
    _parametros = ("d",)

    def __init__(self, dominio, rezagos=1, componentes="prediccion", *,
                 max_componentes: int | None = None, frac_val: float = 0.2, pliegues: int = 1,
                 h_val: int = 1):
        super().__init__(dominio, None, rezagos)
        self._criterio = _criterio(componentes)
        if max_componentes is not None and max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        if h_val < 1:
            raise ValueError("h_val debe ser >= 1.")
        bloques_de_validacion(100, frac_val, pliegues)            # valida frac_val y pliegues
        self.componentes = componentes
        self.max_componentes = None if max_componentes is None else int(max_componentes)
        self._validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues), h_val=int(h_val))
        self.estimador_ = "yule_walker" if self.rezagos_ == [1] else "mco"
        self.mu_ = self.d_ = self.A_ = None

    # ---------- ajuste ----------
    def ajustar(self, X) -> "FARBosq":
        G = self.tau.size
        X = curvas(X, G)
        T, L, m = X.shape[0], self.rezagos_, self.m
        if T <= m + 2:
            raise ValueError(f"Muy pocas curvas (T={T}) para rezago máximo {m}.")
        self.X_ent_, self._seleccion = X, None
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        Z = (X - self.mu_) * raiz_w                               # L2 -> euclidiana
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        self.autovalores_ = self.importancia_ = s**2 / T          # todos los lambda_j
        tope = min(T - 2, G) if self.estimador_ == "yule_walker" else s.size
        d = self._elegir_d(X, s, tope)
        if not 1 <= d <= tope:
            raise ValueError(f"d={d} fuera de [1, {tope}] para T={T}, G={G}.")
        if self.estimador_ == "mco" and d * len(L) >= T - m - 1:
            raise ValueError(f"d={d} componentes x {len(L)} rezagos exceden las "
                             f"{T - m} observaciones; bajar componentes o rezagos.")
        Vt = Vt[:d]
        Vt = Vt * np.sign(Vt[np.arange(d), np.abs(Vt).argmax(axis=1)])[:, None]
        self.d_ = d
        lam = self.autovalores_[:d]
        self.autofunciones_ = Vt / raiz_w                         # (d, G)
        self.scores_ = Z @ Vt.T                                   # (T, d)
        if self.estimador_ == "yule_walker":
            self._B1 = None
            self.A_ = {1: self._yule_walker(1)}
        else:
            self._B1 = self._mco(1)
            self.A_ = {i: self._B1[a * d:(a + 1) * d].T for a, i in enumerate(L)}
        raiz_l = np.sqrt(lam)
        self.pesos_ = np.zeros((d * len(L), G * len(L)))
        self.cargas_ = np.empty((d * len(L), G))
        for a, i in enumerate(L):
            self.pesos_[a * d:(a + 1) * d, a * G:(a + 1) * G] = self.autofunciones_ / raiz_l[:, None]
            self.cargas_[a * d:(a + 1) * d] = (self.A_[i] * raiz_l).T @ self.autofunciones_
        normas = np.sqrt((self.cargas_**2 * self.w).sum(axis=1))
        self.direcciones_ = self.cargas_ / np.where(normas > 0, normas, 1.0)[:, None]
        self.n_obs_ = (T, T - m)
        self.sigma_ = self._covarianza(self.scores_[m:] - self.predecir_scores(X)[:-1])
        self.error_reconstruccion_ = self.error_reconstruccion(X)
        self.condicion_ = float(lam[0] / lam[-1])
        return self

    def _elegir_d(self, X, s, tope: int) -> int:
        """d según el criterio; con "prediccion" deja también la `Seleccion`."""
        if self._criterio == "fijo":
            return int(self.componentes)
        if self._criterio == "varianza":
            d, _ = componentes_por_varianza(s, float(self.componentes), self.max_componentes)
            return min(d, tope)
        v = self._validacion
        d, self._seleccion = seleccionar_por_validacion(
            X, self.dominio, lambda c: FARBosq(self.dominio, self.rezagos_, int(c)),
            range(1, min(self.max_componentes or self.tau.size, tope) + 1), "prediccion",
            ("d",), v["frac_val"], v["pliegues"], v["h_val"])
        return int(d)

    def _yule_walker(self, h: int) -> np.ndarray:
        """A_h = C_h Lambda^{-1} (d, d): xi_{t+h} ~ A_h xi_t, con C_h = Cov(xi_{t+h}, xi_t)."""
        xi = self.scores_
        if xi.shape[0] <= h:
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        origen, destino = xi[:-h], xi[h:]
        C_h = destino.T @ origen / origen.shape[0]
        return C_h / self.autovalores_[:self.d_][None, :]          # C_0 diagonal

    def _mco(self, h: int) -> np.ndarray:
        """B (d * nrez, d): xi_{t+h} ~ [xi_{t+1-i}]_{i in rezagos} @ B, por MCO."""
        xi, L, m = self.scores_, self.rezagos_, self.m
        origenes = np.arange(m - 1, xi.shape[0] - h)
        if origenes.size <= self.d_ * len(L):
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        Z = np.hstack([xi[origenes + 1 - i] for i in L])
        B, *_ = np.linalg.lstsq(Z, xi[origenes + h], rcond=None)
        return B

    def _clon(self) -> "FARBosq":
        return FARBosq(self.dominio, self.rezagos_, self.componentes,
                       max_componentes=self.max_componentes, **self._validacion)

    def _estimador(self) -> str:
        return self.estimador_

    def _resumen_propio(self) -> dict:
        return {"condicion": self.condicion_}

    # ---------- coordenadas ----------
    def proyectar(self, X) -> np.ndarray:
        X = curvas(X, self.tau.size)
        return ((X - self.mu_) * self.w) @ self.autofunciones_.T

    def reconstruir(self, xi) -> np.ndarray:
        return self.mu_ + np.atleast_2d(xi) @ self.autofunciones_

    # ---------- pronostico ----------
    def predecir_scores(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """(n - m + 1, d): scores del pronóstico a h pasos desde cada origen con historia completa."""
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
            return S[:, 0]
        if modo != "directo":
            raise ValueError("modo debe ser 'iterado' o 'directo'.")
        if self.estimador_ == "yule_walker":
            return S[:, 0] @ (self.A_[1] if h == 1 else self._yule_walker(h)).T
        B = self._B1 if h == 1 else self._mco(h)
        return np.hstack([S[:, i - 1] for i in L]) @ B

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """(n - m + 1, G): la fila k pronostica la curva h pasos después de X[k + m - 1]."""
        return self.reconstruir(self.predecir_scores(X, h, modo))

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        """Radio espectral de la matriz compañera (d m x d m); < 1 si es estable."""
        d, m = self.d_, self.m
        C = np.zeros((d * m, d * m))
        for i, A in self.A_.items():
            C[:d, (i - 1) * d:i * d] = A
        C[d:, :-d] = np.eye(d * (m - 1))
        return float(np.max(np.abs(np.linalg.eigvals(C))))

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi_i(tau, s) en la grilla (G, G) del rezago i (por defecto, el primero de `rezagos_`)."""
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = self.rezagos_[0] if rezago is None else int(rezago)
        if i not in self.A_:
            raise ValueError(f"rezago {i} no esta en {self.rezagos_}.")
        return self.autofunciones_.T @ self.A_[i] @ self.autofunciones_

    def error_reconstruccion(self, X) -> float:
        """Error L2 relativo de reconstruir X con d componentes."""
        X = curvas(X, self.tau.size)
        R = X - self.reconstruir(self.proyectar(X))
        num = np.sum(R**2 * self.w, axis=1).sum()
        den = np.sum((X - self.mu_) ** 2 * self.w, axis=1).sum()
        return float(np.sqrt(num / den))


def ajustar_bosq(X, dominio, rezagos=1, componentes="prediccion", **validacion) -> FARBosq:
    """`FARBosq(dominio, rezagos, componentes, **validacion).ajustar(X)`.

    X (T, G): curvas ya representadas sobre la grilla de `dominio`, sólo entrenamiento.
    `validacion`: max_componentes, frac_val, pliegues, h_val.
    """
    return FARBosq(dominio, rezagos, componentes, **validacion).ajustar(X)
