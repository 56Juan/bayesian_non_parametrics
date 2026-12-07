"""FGARCH(1,1) funcional de Aue, Horvath y Pellatt (2017), con exogena opcional (FGARCH-X).

    y_t(tau) = sigma_t(tau) eps_t(tau),   E[eps_t(tau)^2] = 1
    sigma_t^2(tau) = delta(tau) + int alpha(tau,s) y_{t-1}^2(s) ds
                     + int beta(tau,s) sigma_{t-1}^2(s) ds [+ int gamma(tau,s) Z_{t-1}(s) ds]

con delta, alpha, beta >= 0 (operadores integrales que mandan funciones no negativas en
no negativas). Estimacion de la sec. 3 del paper: se proyecta sobre una base phi_1..phi_M,

    delta = phi'd,  alpha = phi'A phi,  beta = phi'B phi,  gamma = phi'C phi,

y con u_t = <y_t^2, phi>, v_t = <sigma_t^2, phi> = Gram s_t el modelo es lineal en las
proyecciones: s_t = d + A u_{t-1} + B v_{t-1} [+ C z_{t-1}],  sigma_t^2 = Phi s_t. Con base
ortonormal (Gram = I) es la ecuacion (3.3) del paper.

Estimadores (`estimador`):
  "mco"  minimos cuadrados de la recursion truncada del paper (por defecto). `inicio`
         fija el tratamiento del pasado no observado: "intercepto" (por defecto; suma
         infinita en el intercepto, reproduce la Tabla 4.1 del paper), "cero" (trunca
         tambien el intercepto, la formula impresa) o "media".
  "qml"  cuasi-verosimilitud sobre las proyecciones (extension; base no negativa).
Bases: `con_fpca` (autofunciones de la covarianza de y^2, M por proporcion de varianza,
como propone el paper), `con_fourier`, `con_bsplines` (no negativa, Gram banda) o una
matriz Phi propia. `intercepto="media"` usa delta~ = ybar2 - (alpha + beta) ybar2, la
alternativa del paper, que no queda atrapada en el span de la base.

Parametros y cuantiles de eps salen del entrenamiento; el filtrado posterior usa
parametros fijos e informacion hasta t. Con una base con signos el modelo no garantiza
sigma^2 > 0; los valores bajo `piso_` se llevan a ese piso (`frac_piso_` los cuenta).
Estacionariedad: `persistencia()` (radio espectral del operador medio) no basta cuando eps
tiene colas pesadas; `exponente_lyapunov` ("hs": condicion del paper; "producto": el
exponente superior) y el aviso de `ajustar` la revisan sobre el operador aleatorio.
"""

from __future__ import annotations

import warnings

import numpy as np

from ...bases.bsplines import BaseBSpline
from ...bases.fourier import BaseFourier
from ...utils.quadrature import como_dominio
from .base import ModeloVarianza, curvas
from .estimacion import estimar_mco, estimar_qml
from .proyeccion import autofunciones_cuadrados, componentes_por_varianza_cuadrados
from .recursion import filtrar

__all__ = ["FGARCH11", "BASES"]

BASES = ("bspline", "fourier", "fpca")


class FGARCH11(ModeloVarianza):
    def __init__(self, tau, Phi, pesos_tau=None, maxiter: int = 2000, exogena: bool = False, *,
                 estimador: str = "mco", inicio: str = "intercepto", intercepto: str = "mco",
                 positividad: bool | None = None):
        super().__init__(tau, pesos_tau)
        Phi = np.asarray(Phi, dtype=float)
        if Phi.ndim == 1:
            Phi = Phi[:, None]
        if Phi.shape[0] != self.tau.size:
            raise ValueError(f"Phi debe ser ({self.tau.size}, M); recibido {Phi.shape}.")
        if estimador not in ("mco", "qml"):
            raise ValueError("estimador debe ser 'mco' o 'qml'.")
        if inicio not in ("cero", "intercepto", "media"):
            raise ValueError("inicio debe ser 'cero', 'intercepto' o 'media'.")
        if intercepto not in ("mco", "media"):
            raise ValueError("intercepto debe ser 'mco' o 'media'.")
        no_negativa = bool(Phi.min() >= -1e-12)
        if positividad is None:
            positividad = no_negativa
        if positividad and not no_negativa:
            raise ValueError("positividad=True exige una base no negativa (p. ej. B-splines).")
        if estimador == "qml" and not positividad:
            raise ValueError("El QML exige una base no negativa y positividad.")
        if exogena and not positividad:
            raise ValueError("El FGARCH-X exige una base no negativa y positividad.")
        if intercepto == "media" and exogena:
            raise ValueError("intercepto='media' no esta definido con exogena.")
        self.Phi = np.clip(Phi, 0.0, None) if positividad else Phi
        self.gram_ = self.Phi.T @ (self.Phi * self.w[:, None])
        if np.linalg.eigvalsh(self.gram_).min() <= 1e-12 * np.trace(self.gram_):
            raise ValueError("La base es linealmente dependiente en la grilla.")
        self.maxiter = int(maxiter)
        self.exogena = bool(exogena)
        self.estimador, self.inicio, self.intercepto = estimador, inicio, intercepto
        self.positividad = bool(positividad)
        self.d_ = self.A_ = self.B_ = self.C_ = None
        self.z_escala_ = None
        self.delta_fuera_ = np.zeros(self.tau.size)
        self.piso_ = 1e-300
        self.qml_ = self.objetivo_ = self.frac_piso_ = None

    # ---------- constructores ----------
    @classmethod
    def con_bsplines(cls, tau, M: int, grado: int = 3, pesos_tau=None, **kw) -> "FGARCH11":
        grado = min(grado, M - 1)
        return cls(tau, BaseBSpline(tau, M, grado, pesos_tau).Phi, pesos_tau, **kw)

    @classmethod
    def con_fourier(cls, tau, M: int, pesos_tau=None, **kw) -> "FGARCH11":
        """Base de Fourier de M funciones (M impar); con signos, sin cotas de positividad."""
        return cls(tau, BaseFourier(tau, M, pesos_tau).Phi, pesos_tau, **kw)

    @classmethod
    def con_fpca(cls, tau, Y_ent, M: int | None = None, varianza: float = 0.9,
                 max_componentes: int = 5, pesos_tau=None, **kw) -> "FGARCH11":
        """Base = autofunciones de D_n, la covarianza empirica de los cuadrados (paper, 3.8).

        Con `M` se fija el numero de autofunciones; sin `M`, es el menor que explica la
        proporcion `varianza` de la variabilidad de y^2 (tope `max_componentes`).
        `Y_ent` es el entrenamiento: nada de la prueba entra a la base. Las autofunciones
        tienen signos y sigma^2 = Phi s puede salir <= 0 donde Phi < 0; por eso el
        intercepto por defecto es delta~ (`intercepto="media"`), que ancla la media de
        largo plazo a la curva media de y^2.
        """
        dom = como_dominio(tau, pesos_tau)
        kw.setdefault("intercepto", "media")             # con signos, delta~ evita sigma^2 <= 0
        Phi, lam = autofunciones_cuadrados(curvas(Y_ent, dom.tau.size), dom.w)
        if M is None:
            M, acum = componentes_por_varianza_cuadrados(lam, varianza, max_componentes)
        else:
            if not 1 <= M <= lam.size:
                raise ValueError(f"M={M} fuera de [1, {lam.size}].")
            acum = np.cumsum(lam) / lam.sum()
        modelo = cls(dom, Phi[:, :M], None, **kw)
        modelo.lam_fpca_, modelo.varianza_fpca_ = lam, acum
        return modelo

    @classmethod
    def con_base(cls, tau, base: str, M: int | None = None, Y_ent=None, **kw) -> "FGARCH11":
        """Construye con la base por nombre: "bspline", "fourier" o "fpca" (esta pide `Y_ent`)."""
        if base == "bspline":
            return cls.con_bsplines(tau, M, **kw)
        if base == "fourier":
            return cls.con_fourier(tau, M, **kw)
        if base == "fpca":
            if Y_ent is None:
                raise ValueError("La base 'fpca' sale de las curvas de entrenamiento: falta Y_ent.")
            return cls.con_fpca(tau, Y_ent, M, **kw)
        raise ValueError(f"base debe ser uno de {BASES}; recibido {base!r}.")

    @classmethod
    def forma_escalar(cls, tau, Y_ent, pesos_tau=None, **kw) -> "FGARCH11":
        """Gemela escalar: sigma_t^2(tau) = kappa(tau) s_t, kappa = media de y^2 en entrenamiento."""
        kappa = np.mean(curvas(Y_ent, np.size(getattr(tau, "tau", tau))) ** 2, axis=0)
        return cls(tau, kappa / max(kappa.max(), 1e-300), pesos_tau, **kw)

    @property
    def M(self) -> int:
        return self.Phi.shape[1]

    # ---------- coordenadas ----------
    def proyectar_cuadrados(self, Y) -> np.ndarray:
        return (curvas(Y, self.tau.size) ** 2 * self.w) @ self.Phi

    def proyectar_exogena(self, Y, Z) -> np.ndarray:
        """z_t normalizado (n, M); ceros si el modelo no usa exogena."""
        n = curvas(Y, self.tau.size).shape[0]
        if not self.exogena:
            return np.zeros((n, self.M))
        if Z is None:
            raise ValueError("Este FGARCH-X necesita la curva exogena Z.")
        Z = curvas(Z, self.tau.size)
        if Z.shape[0] != n or Z.min() < 0:
            raise ValueError("Z debe tener una fila por curva de Y y ser no negativa.")
        z = (Z * self.w) @ self.Phi
        return z if self.z_escala_ is None else z / self.z_escala_

    # ---------- ajuste ----------
    def ajustar(self, Y, Z=None) -> "FGARCH11":
        Y = curvas(Y, self.tau.size)
        U = self.proyectar_cuadrados(Y)
        if U.shape[0] < 10:
            raise ValueError("Muy pocas curvas para el FGARCH.")
        self.z_escala_ = None
        Zx = self.proyectar_exogena(Y, Z)
        if self.exogena:
            self.z_escala_ = max(float(Zx.mean()), 1e-300)
            Zx = Zx / self.z_escala_
        if self.estimador == "qml":
            r = estimar_qml(self.gram_, U, Zx, self.exogena, self.maxiter)
        else:
            r = estimar_mco(self.gram_, U, Zx, self.exogena, self.positividad,
                            self.inicio, self.maxiter)
        self.d_, self.A_, self.B_, self.C_ = r["d"], r["A"], r["B"], r["C"]
        self.u0_, self.z0_, self.optim_ = r["u0"], r["z0"], r["optim"]
        self.objetivo_, self.qml_ = r["objetivo"], r["qml"]
        self.delta_fuera_ = np.zeros(self.tau.size)
        if self.intercepto == "media":
            self._intercepto_por_media(Y, U)
        self.piso_ = max(1e-8 * float(np.mean(Y**2)), 1e-300)
        if self.persistencia() >= 1:
            warnings.warn(f"Persistencia {self.persistencia():.3f} >= 1: no estacionario.")
        cruda = self._coef_un_paso(Y, Z)[:-1] @ self.Phi.T + self.delta_fuera_
        self.frac_piso_ = float(np.mean(cruda <= self.piso_))
        self._calibrar(Y, np.maximum(cruda, self.piso_))
        lyap = self.exponente_lyapunov("producto")
        if lyap >= 0:                                    # la persistencia (radio del operador medio) no lo ve
            warnings.warn(f"Exponente de Lyapunov {lyap:.3f} >= 0: alpha eps^2 + beta no es "
                          "contractivo en promedio (sin solucion estacionaria).")
        return self

    def _intercepto_por_media(self, Y, U) -> None:
        """delta~ = ybar2 - (alpha + beta) ybar2 (paper, sec. 4.1): reemplaza al intercepto MCO.

        La parte de delta~ dentro del span de la base pasa a `d_`; la ortogonal a ese span
        queda en `delta_fuera_` y se suma a toda varianza. Asi la media de largo plazo
        del modelo reproduce la curva media de y^2 del entrenamiento.
        """
        ubar = U.mean(axis=0)
        delta = (Y**2).mean(axis=0) - self.Phi @ ((self.A_ + self.B_) @ ubar)
        self.d_ = np.linalg.solve(self.gram_, self.Phi.T @ (self.w * delta))
        self.delta_fuera_ = delta - self.Phi @ self.d_

    # ---------- filtrado y pronostico ----------
    def _coef_un_paso(self, Y, Z=None) -> np.ndarray:
        """Fila t (t = 0..n): s_{t | t-1}; la fila n es el pronostico de la curva siguiente."""
        if self.d_ is None:
            raise RuntimeError("Ajustar el modelo antes de filtrar.")
        U, Zx = self.proyectar_cuadrados(Y), self.proyectar_exogena(Y, Z)
        S, _ = filtrar(self.d_, self.A_, self.B_, self.C_, self.gram_,
                       np.vstack([U, U[-1:]]), np.vstack([Zx, Zx[-1:]]), self.u0_, self.z0_)
        return S

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        cruda = self._coef_un_paso(Y, Z)[:-1] @ self.Phi.T + self.delta_fuera_
        return np.maximum(cruda, self.piso_)

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        S = self._coef_un_paso(Y, Z)[1:]                 # fila t: s_{t+1 | t}
        P = (self.A_ + self.B_) @ self.gram_
        cte = self.d_ + self.C_ @ self.z0_
        for _ in range(h - 1):
            S = cte + S @ P.T
        return np.maximum(S @ self.Phi.T + self.delta_fuera_, self.piso_)

    # ---------- diagnostico ----------
    def persistencia(self) -> float:
        """Radio espectral de (A + B) Gram: < 1 para estacionariedad en covarianza de v_t."""
        return float(np.max(np.abs(np.linalg.eigvals((self.A_ + self.B_) @ self.gram_))))

    def exponente_lyapunov(self, metodo: str = "hs") -> float:
        """Exponente de Lyapunov del operador aleatorio gamma_t(t,s) = alpha(t,s) eps_t^2(s) + beta(t,s).

        "hs"        E log ||gamma_0||_S con la norma de Hilbert-Schmidt: la condicion (2.1) del
                    Teorema 2.1 del paper (< 0 basta para una solucion estrictamente
                    estacionaria). Es suficiente, no necesaria, y con eps rugoso es muy
                    conservadora: ||alpha eps^2||_S crece con sqrt(E eps^4) aunque la integral
                    promedie el ruido.
        "producto"  exponente superior: crecimiento medio de ||gamma_t ... gamma_1 x|| con los
                    eps de entrenamiento (iteracion de un vector en las M coordenadas de la
                    base, donde vive el rango de gamma). Es el que decide estacionariedad;
                    siempre <= "hs".
        La esperanza se aproxima con los eps de entrenamiento.
        """
        if self.E_ent_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el exponente.")
        e2 = self.E_ent_**2
        if metodo == "hs":
            alfa, beta, W = self.nucleo_alpha(), self.nucleo_beta(), np.outer(self.w, self.w)
            normas = [np.sum((alfa * e[None, :] + beta) ** 2 * W) for e in e2]
            return float(np.mean(0.5 * np.log(np.maximum(normas, 1e-300))))
        if metodo != "producto":
            raise ValueError("metodo debe ser 'hs' o 'producto'.")
        PhiW, BG = self.Phi * self.w[:, None], self.B_ @ self.gram_
        c = np.full(self.M, 1.0 / np.sqrt(self.M))
        calentamiento, acum = min(50, len(e2) // 10), 0.0
        for i, e in enumerate(e2):
            c = self.A_ @ (PhiW.T @ (e * (self.Phi @ c))) + BG @ c    # Gamma_t c, c = coeficientes de f
            nc = float(np.linalg.norm(c))
            if nc <= 1e-300:
                return -np.inf
            c = c / nc
            if i >= calentamiento:
                acum += np.log(nc)
        return float(acum / (len(e2) - calentamiento))

    def omega(self) -> np.ndarray:
        return self.Phi @ self.d_ + self.delta_fuera_

    def nucleo_alpha(self) -> np.ndarray:
        return self.Phi @ self.A_ @ self.Phi.T

    def nucleo_beta(self) -> np.ndarray:
        return self.Phi @ self.B_ @ self.Phi.T

    def nucleo_gamma(self) -> np.ndarray:
        """Nucleo de la exogena, en unidades de Z normalizado por su media de entrenamiento."""
        return self.Phi @ self.C_ @ self.Phi.T

    def n_parametros(self) -> int:
        return self.M + (3 if self.exogena else 2) * self.M**2
