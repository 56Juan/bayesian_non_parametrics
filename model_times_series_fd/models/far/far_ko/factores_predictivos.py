"""FAR con factores predictivos (Kargin y Onatski, 2008, JMVA 99(10), 2508-2526,
doi 10.1016/j.jmva.2008.03.001).

En vez de truncar Psi a las direcciones de mayor varianza de X_t (FPCA), busca el operador
de rango k que minimiza el error de prediccion a un paso:

    Psi_k = argmin_{rango(Psi) <= k} E || X_{t+1} - mu - Psi (X_t - mu) ||^2.

Como ese ECM es cte + ||Psi Gamma^{1/2} - F Gamma^{-1/2}||_HS^2, Psi_k sale de la mejor
aproximacion de rango k de F Gamma^{-1/2}. Estimador del paper (`estimador="kargin_onatski"`),
con Gamma y F de `comun.grilla`:

    Gamma_alpha = Gamma + alpha I,   Phi = Gamma_alpha^{-1/2} F' F Gamma_alpha^{-1/2},
    Phi x_j = sigma_j^2 x_j,   b_j = Gamma_alpha^{-1/2} x_j,   a_j = F b_j,
    Psi = sum_{j<=k} a_j (x) b_j.

Gamma_alpha^{-1/2} se calcula con `eigh`; x_j y sigma_j, con la SVD de F Gamma_alpha^{-1/2}.
`importancia_` = sigma_j^2, la baja del ECM de un paso que aporta el factor j (exacta en la
muestra con alpha = 0: Teorema 2 del paper). Con rezagos, Gamma es la covarianza del estado
apilado. k se recorta al rango numerico de F (`FARGrilla._rango`): mas alla sigma_j = 0.

`estimador="rrr_ridge"` es la version anterior del paquete: ridge B = (D'D + lam I)^{-1} D'Y y
rango reducido sobre los ajustados D B (B_k = B V_k V_k'). Usa Gamma_alpha^{-1} Gamma
Gamma_alpha^{-1} donde el paper usa Gamma_alpha^{-1}: coincide con el paper solo con alpha = 0
(salvo O(1/n), porque sus momentos usan los origenes de la regresion). Se conserva sin cambios
para reproducir corridas viejas.

`escala_alpha="traza"` (por defecto): alpha relativo, alpha tr(Gamma)/dim (en "rrr_ridge",
lam = alpha tr(D'D)/dim, como antes). `"absoluta"`: alpha tal cual, la escala del paper. El
alpha = 0.73 del paper esta en la escala absoluta de sus datos y no se traslada a la relativa.
"""

from __future__ import annotations

import itertools

import numpy as np

from ....utils.quadrature import como_dominio
from ..comun import FARGrilla, fijar_signo, raiz_inversa, seleccionar_por_validacion

__all__ = ["FactoresPredictivos", "seleccionar_factores", "ESTIMADORES"]

ESTIMADORES = ("kargin_onatski", "rrr_ridge")
_ESCALAS = ("traza", "absoluta")


class FactoresPredictivos(FARGrilla):
    """FAR de rango k con factores predictivos; interfaz comun de `comun.FARGrilla`.

    `pesos_` son los b_j (que combinacion de la curva de hoy forma cada factor), `cargas_` los
    a_j (curva que suma cada factor al pronostico), `direcciones_`, las cargas con norma uno, e
    `importancia_`, los sigma_j^2 (baja del ECM a un paso de cada factor).
    """

    metodo = "ko"
    _parametros = ("k", "alpha")

    def __init__(self, tau, k: int = 1, alpha: float = 1e-2, rezagos=1, pesos_tau=None, *,
                 estimador: str = "kargin_onatski", escala_alpha: str = "traza"):
        super().__init__(tau, k, rezagos, pesos_tau)
        if alpha < 0:
            raise ValueError("alpha debe ser >= 0.")
        if estimador not in ESTIMADORES:
            raise ValueError(f"estimador debe ser uno de {ESTIMADORES}; recibido {estimador!r}.")
        if escala_alpha not in _ESCALAS:
            raise ValueError(f"escala_alpha debe ser uno de {_ESCALAS}; recibido {escala_alpha!r}.")
        self.alpha = float(alpha)
        self.estimador, self.escala_alpha = estimador, escala_alpha

    def _operador(self, h: int, guardar: bool = False) -> np.ndarray:
        if self.estimador == "rrr_ridge":
            return self._rrr(h, guardar)
        Gam, F = self._momentos(h)
        dim = Gam.shape[0]
        alpha = self.alpha * np.trace(Gam) / dim if self.escala_alpha == "traza" else self.alpha
        R = raiz_inversa(Gam + alpha * np.eye(dim))
        _, s, Xt = np.linalg.svd(F @ R, full_matrices=False)
        k = min(self.k, self._rango(F))
        Bk = fijar_signo(R @ Xt[:k].T)                  # b_j = Gamma_alpha^{-1/2} x_j
        Ak = F @ Bk                                     # a_j = F b_j
        if guardar:
            self._guardar(Bk, Ak, s**2)
        return Bk @ Ak.T

    def _rrr(self, h: int, guardar: bool = False) -> np.ndarray:
        """Estimador anterior ("rrr_ridge"), con la misma aritmetica de siempre."""
        Z, L, m = self._Z, self.rezagos_, self.m
        origenes = np.arange(m - 1, Z.shape[0] - h)
        if origenes.size < 2:
            raise ValueError(f"Muy pocas curvas de entrenamiento para h={h}.")
        D = np.hstack([Z[origenes + 1 - i] for i in L])
        Y = Z[origenes + h]
        DtD = D.T @ D
        lam = (self.alpha * np.trace(DtD) / DtD.shape[0] if self.escala_alpha == "traza"
               else self.alpha * D.shape[0])
        B = np.linalg.solve(DtD + lam * np.eye(DtD.shape[0]), D.T @ Y)
        _, s, Vt = np.linalg.svd(D @ B, full_matrices=False)
        k = min(self.k, Vt.shape[0])
        Vk = Vt[:k].T
        if guardar:
            self.s_ = s
            self._guardar(B @ Vk, Vk, s**2 / D.shape[0])
            self.direcciones_ = self.cargas_                # V_k ya tiene norma uno
        return B @ Vk @ Vk.T

    def varianza_explicada(self) -> float:
        """Nombre anterior de `proporcion_explicada`."""
        return self.proporcion_explicada()

    def _clon(self) -> "FactoresPredictivos":
        return FactoresPredictivos(self.dominio, self.k, self.alpha, self.rezagos_,
                                   estimador=self.estimador, escala_alpha=self.escala_alpha)

    def _candidato(self):
        return (self.k, self.alpha)

    def _estimador(self) -> str:
        return self.estimador

    def _resumen_propio(self) -> dict:
        return {"k": self.k, "alpha": self.alpha, "escala_alpha": self.escala_alpha}


def seleccionar_factores(X, tau, ks=(1, 2, 3), alphas=(1e-3, 1e-2, 1e-1, 1.0), rezagos=1,
                         frac_val: float = 0.2, pesos_tau=None, *, pliegues: int = 1,
                         h_val: int = 1, estimador: str = "kargin_onatski",
                         escala_alpha: str = "traza") -> tuple[dict, "Seleccion"]:
    """Elige (k, alpha) por RMSE_F a `h_val` pasos en validacion hacia adelante
    (`validar_por_prediccion`: bloques al final de X, sin tocar la prueba).

    Devuelve (elegido, `Seleccion` con errores {(k, alpha): RMSE_F});
    `FactoresPredictivos(dominio, **elegido).ajustar(X, seleccion)` arma el modelo elegido.
    """
    dom = como_dominio(tau, pesos_tau)
    (k, a), sel = seleccionar_por_validacion(
        X, dom, lambda c: FactoresPredictivos(dom, c[0], c[1], rezagos, estimador=estimador,
                                              escala_alpha=escala_alpha),
        itertools.product(ks, alphas), "prediccion", ("k", "alpha"), frac_val, pliegues, h_val)
    return ({"k": k, "alpha": a, "rezagos": rezagos, "estimador": estimador,
             "escala_alpha": escala_alpha}, sel)
