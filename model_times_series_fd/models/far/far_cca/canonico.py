"""FAR por correlacion canonica funcional (Leurgans, Moyeed y Silverman, 1993, JRSS-B 55(3),
725-740, doi 10.1111/j.2517-6161.1993.tb01936.x).

Busca las combinaciones de la curva de hoy cuyo puntaje esta mas correlacionado con alguna
combinacion de la curva de manana:

    max_{b, c} corr(<S_t, b>, <z_{t+1}, c>).

Optimizando c queda F' Gamma_Y^{-1} F b = r^2 Gamma b, con Gamma_Y la covarianza de la curva
(con un rezago, Gamma_Y = Gamma; Gamma y F de `comun.grilla`). En dimension infinita el problema esta
mal puesto (la correlacion se acerca a 1 con direcciones rugosas), asi que se penaliza la
curvatura, en ambos lados:

    Gamma_l = Gamma + l P,   z' P z = int b''(tau)^2 dtau   (b = z / sqrt(w)),

P = diag(1/sqrt(w)) R' diag(w) R diag(1/sqrt(w)), con R la segunda diferencia sobre la grilla
(nodos interiores, pesos del dominio). Se resuelve F' Gamma_Y,l^{-1} F b = r^2 Gamma_l b con las
raices inversas (`eigh`) y la SVD de Gamma_Y,l^{-1/2} F Gamma_l^{-1/2}; se toman los k primeros.

Los b_j son Gamma_l-ortonormales, no Gamma-ortonormales, asi que el operador es la regresion
de z_{t+1} sobre los factores <S_t, b_j>:

    Psi = F B (B' Gamma B)^{-1} B',   cargas_ = columnas de F B (B' Gamma B)^{-1}.

`importancia_` = r_j^2, la correlacion canonica (regularizada) al cuadrado de cada factor. NO es la
baja del ECM: un factor muy correlacionado pero de varianza minima predice poco.
k se recorta al rango numerico de F (`FARGrilla._rango`): mas alla r_j = 0, y los b_j serian
direcciones arbitrarias del nucleo que, en la regresion conjunta, inflan el radio espectral.
`escala_suavidad="traza"` (por defecto): l = suavidad tr(Gamma_Y) / tr(P); `"absoluta"`: l = suavidad.
"""

from __future__ import annotations

import itertools

import numpy as np

from ....utils.quadrature import como_dominio
from ..comun import FARGrilla, fijar_signo, raiz_inversa, seleccionar_por_validacion

__all__ = ["FARCanonico", "seleccionar_canonico", "penalizacion_curvatura"]

_ESCALAS = ("traza", "absoluta")


def penalizacion_curvatura(dominio) -> np.ndarray:
    """P (G, G) con z' P z = int b''(tau)^2 dtau para b = z / sqrt(w): segunda diferencia en
    los nodos interiores, integrada con los pesos del dominio."""
    tau, w = dominio.tau, dominio.w
    G = tau.size
    if G < 3:
        raise ValueError("La penalizacion de curvatura necesita al menos 3 puntos.")
    h = np.diff(tau)
    c = 2.0 / (h[:-1] + h[1:])
    r = np.arange(G - 2)
    R = np.zeros((G - 2, G))
    R[r, r] = c / h[:-1]
    R[r, r + 1] = -c * (1.0 / h[:-1] + 1.0 / h[1:])
    R[r, r + 2] = c / h[1:]
    Rz = R / np.sqrt(w)
    return Rz.T @ (w[1:-1, None] * Rz)


class FARCanonico(FARGrilla):
    """FAR de rango k sobre las k primeras correlaciones canonicas; interfaz de `comun.FARGrilla`.

    `pesos_` son los b_j (pesos canonicos de la curva de hoy), `cargas_` los coeficientes de la
    regresion de la curva de manana sobre los factores e `importancia_`, los r_j^2 (correlacion
    canonica al cuadrado; no es la baja del ECM).
    """

    metodo = "cca"
    _parametros = ("k", "suavidad")

    def __init__(self, tau, k: int = 1, suavidad: float = 1.0, rezagos=1, pesos_tau=None, *,
                 escala_suavidad: str = "traza"):
        super().__init__(tau, k, rezagos, pesos_tau)
        if suavidad < 0:
            raise ValueError("suavidad debe ser >= 0.")
        if escala_suavidad not in _ESCALAS:
            raise ValueError(f"escala_suavidad debe ser uno de {_ESCALAS}; "
                             f"recibido {escala_suavidad!r}.")
        self.suavidad, self.escala_suavidad = float(suavidad), escala_suavidad
        self.P_ = penalizacion_curvatura(self.dominio)

    def _operador(self) -> np.ndarray:
        Gam, F = self._momentos()
        Z = self._Z
        Gy = Z.T @ Z / Z.shape[0]
        lam = self.suavidad * (np.trace(Gy) / np.trace(self.P_)
                               if self.escala_suavidad == "traza" else 1.0)
        Ry = raiz_inversa(Gy + lam * self.P_)
        Rs = raiz_inversa(Gam + lam * np.kron(np.eye(len(self.rezagos_)), self.P_))
        _, r, Xt = np.linalg.svd(Ry @ F @ Rs, full_matrices=False)
        k = min(self.k, self._rango(F))
        Bk = fijar_signo(Rs @ Xt[:k].T)                         # pesos canonicos b_j
        Ak = F @ Bk @ np.linalg.pinv(Bk.T @ Gam @ Bk, hermitian=True)
        self.suavidad_efectiva_ = float(lam)
        self._guardar(Bk, Ak, r**2)
        return Bk @ Ak.T

    def _clon(self) -> "FARCanonico":
        return FARCanonico(self.dominio, self.k, self.suavidad, self.rezagos_,
                           escala_suavidad=self.escala_suavidad)

    def _candidato(self):
        return (self.k, self.suavidad)

    def _estimador(self) -> str:
        return "canonico"

    def _resumen_propio(self) -> dict:
        return {"k": self.k, "suavidad": self.suavidad, "escala_suavidad": self.escala_suavidad}


def seleccionar_canonico(X, tau, ks=(1, 2, 3), suavidades=(1e-4, 1e-2, 1.0, 1e2, 1e4),
                         rezagos=1, frac_val: float = 0.2, pesos_tau=None, *, pliegues: int = 1,
                         h_val=1, escala_suavidad: str = "traza",
                         pliegue=None) -> tuple[dict, "Seleccion"]:
    """Elige (k, suavidad) por RMSE_F a `h_val` pasos en validacion hacia adelante
    (`validar_por_prediccion`: bloques al final de X, sin tocar la prueba; `pliegue`, la
    corrección por pliegue).

    Devuelve (elegido, `Seleccion` con errores {(k, suavidad): RMSE_F});
    `FARCanonico(dominio, **elegido).ajustar(X, seleccion)` arma el modelo.
    """
    dom = como_dominio(tau, pesos_tau)
    (k, lam), sel = seleccionar_por_validacion(
        X, dom, lambda c: FARCanonico(dom, c[0], c[1], rezagos, escala_suavidad=escala_suavidad),
        itertools.product(ks, suavidades), "prediccion", ("k", "suavidad"), frac_val, pliegues,
        h_val, pliegue)
    return ({"k": k, "suavidad": lam, "rezagos": rezagos, "escala_suavidad": escala_suavidad},
            sel)
