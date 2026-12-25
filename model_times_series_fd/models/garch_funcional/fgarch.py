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

Clases
------
- `FGARCH11`: FGARCH(1,1) funcional, con exógena opcional (FGARCH-X). Hereda de `ModeloVarianza`.
    - `con_bsplines(tau, M, ...)`: construye el modelo con base de B-splines, no negativa y de
      soporte local.
    - `con_fourier(tau, M, ...)`: construye el modelo con base de Fourier, con signos.
    - `con_fpca(tau, Y_ent, ...)`: construye el modelo con las autofunciones de la covarianza de
      los cuadrados.
    - `con_base(tau, base, ...)`: construye el modelo con la base indicada por nombre.
    - `forma_escalar(tau, Y_ent, ...)`: construye la gemela escalar, en que la varianza cambia de
      nivel pero no de forma.
    - `M`: número de funciones de la base.
    - `proyectar_cuadrados(Y)`: proyecta los cuadrados de las curvas sobre la base.
    - `proyectar_exogena(Y, Z)`: proyecta la exógena, normalizada por su media de entrenamiento.
    - `ajustar(Y, ...)`: estima los parámetros, el piso y los cuantiles de eps con el
      entrenamiento.
    - `varianza_en_muestra(Y, ...)`: calcula la varianza condicional a un paso de cada día
      observado.
    - `pronostico_varianza(Y, ...)`: pronostica la varianza, iterada a h pasos, desde cada día.
    - `persistencia()`: calcula el radio espectral del operador medio, (A + B) Gram.
    - `exponente_lyapunov(...)`: calcula el exponente de Lyapunov, que decide la estacionariedad.
    - `omega()`: devuelve el intercepto delta(τ) de la varianza en la grilla.
    - `nucleo_alpha()`: devuelve el núcleo alpha(τ, s), la reacción a los cuadrados de ayer.
    - `nucleo_beta()`: devuelve el núcleo beta(τ, s), la persistencia de la varianza.
    - `nucleo_gamma()`: devuelve el núcleo gamma(τ, s) de la exógena.
    - `n_parametros()`: cuenta los parámetros de la recursión.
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
    """FGARCH(1,1) funcional de Aue, Horváth y Pellatt (2017), con exógena opcional (FGARCH-X).

    Normalmente se construye con `con_bsplines`, `con_fourier`, `con_fpca` o `con_base`; el
    constructor recibe una base Phi ya evaluada.

    Modelo
    ------
    Heterocedasticidad condicional funcional:
        y_t(τ) = sigma_t(τ) eps_t(τ),
        sigma_t²(τ) = delta(τ) + ∫ alpha(τ,s) y_{t-1}²(s) ds + ∫ beta(τ,s) sigma_{t-1}²(s) ds
                      [+ ∫ gamma(τ,s) Z_{t-1}(s) ds].
    Proyectado sobre la base queda lineal: s_t = d + A u_{t-1} + B v_{t-1} [+ C z_{t-1}].

    Supuestos
    ---------
    - Las curvas tienen media condicional cero: son innovaciones, no la serie original.
    - y_t = sigma_t eps_t, con eps_t independientes e idénticamente distribuidas y E[eps_t(τ)²] =
      1.
    - delta, alpha y beta son no negativos (sólo se garantiza con una base no negativa).
    - Existe solución estacionaria: exponente de Lyapunov "producto" negativo.
    - delta y los núcleos viven en el espacio que genera la base.

    Parámetros del modelo
    ---------------------
    - d (`d_`) o delta (`omega()`), el intercepto.
    - A (`A_`) o alpha (`nucleo_alpha()`), la reacción a los cuadrados de ayer.
    - B (`B_`) o beta (`nucleo_beta()`), la persistencia de la varianza.
    - C (`C_`) o gamma (`nucleo_gamma()`), el efecto de la exógena.

    Ajuste
    ------
    "mco" (por defecto): mínimos cuadrados de la recursión truncada del paper sobre las
    proyecciones de y². "qml": cuasi-verosimilitud, sólo con base no negativa. Ambos con L-BFGS-B y
    gradiente exacto. Después se calibran los cuantiles de eps con el entrenamiento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    Phi : array-like (G, M) o (G,)
        Funciones de la base evaluadas en la grilla.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    maxiter : int, por defecto 2000
        Iteraciones máximas del optimizador.
    exogena : bool, por defecto False
        True agrega la curva exógena Z.
    estimador : {"mco", "qml"}, por defecto 'mco'
        Criterio de estimación.
    inicio : {"intercepto", "cero", "media"}, por defecto 'intercepto'
        Tratamiento del pasado no observado en "mco".
    intercepto : {"mco", "media"}, por defecto 'mco'
        "media" reemplaza el intercepto estimado por delta~ (ver `_intercepto_por_media`).
    positividad : bool o None, por defecto None
        True impone parámetros no negativos; None lo activa si la base es no negativa.

    Atributos
    ---------
    d_, A_, B_, C_ : np.ndarray (M,), (M, M), (M, M), (M, M)
        Parámetros estimados.
    delta_fuera_ : np.ndarray (G,)
        Parte de delta~ fuera del espacio de la base.
    objetivo_, qml_ : float, float o None
        Criterio en el óptimo; `qml_` es None con "mco".
    piso_, frac_piso_ : float, float
        Piso de sigma² y fracción de valores de entrenamiento que lo tocan.
    gram_ : np.ndarray (M, M)
        Gram de la base.

    Restricciones
    -------------
    - Phi debe ser (G, M) con columnas linealmente independientes (ValueError).
    - "qml", la exógena y positividad=True exigen una base no negativa (ValueError).
    - intercepto="media" no está definido con exógena (ValueError).
    - Con una base con signos sigma² puede salir <= 0: esos valores se llevan a `piso_`.
    """

    def __init__(self, tau, Phi, pesos_tau=None, maxiter: int = 2000, exogena: bool = False, *,
                 estimador: str = "mco", inicio: str = "intercepto", intercepto: str = "mco",
                 positividad: bool | None = None):
        """Valida la combinación de base, estimador y restricciones, y calcula la Gram.

        Parámetros
        ----------
        Los de la clase (ver `FGARCH11`).

        Restricciones
        -------------
        - ValueError si la configuración no es válida (ver la clase).
        """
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
        """Modelo con base de B-splines: no negativa y de soporte local.

        Parámetros
        ----------
        tau : array-like (G,) o Dominio
            Grilla de τ, o el `Dominio` que ya trae su ponderación.
        M : int
            Número de funciones.
        grado : int, por defecto 3
            Grado de los splines; se recorta a M - 1.
        pesos_tau : array-like (G,) o None, por defecto None
            Ponderación no negativa de las regiones de τ; None es uniforme.
        **kw : dict
            Opciones del constructor (estimador, inicio, exogena, ...).

        Devuelve
        --------
        FGARCH11
            Modelo sin ajustar.

        Restricciones
        -------------
        - 1 <= M <= G.
        """
        grado = min(grado, M - 1)
        return cls(tau, BaseBSpline(tau, M, grado, pesos_tau).Phi, pesos_tau, **kw)

    @classmethod
    def con_fourier(cls, tau, M: int, pesos_tau=None, **kw) -> "FGARCH11":
        """Modelo con base de Fourier; con signos, sin cotas de positividad.

        Parámetros
        ----------
        tau : array-like (G,) o Dominio
            Grilla de τ, o el `Dominio` que ya trae su ponderación.
        M : int
            Número de funciones.
        pesos_tau : array-like (G,) o None, por defecto None
            Ponderación no negativa de las regiones de τ; None es uniforme.
        **kw : dict
            Opciones del constructor.

        Devuelve
        --------
        FGARCH11
            Modelo sin ajustar.

        Restricciones
        -------------
        - M impar y <= G (ValueError).
        - No admite "qml" ni exógena si M > 1.
        """
        return cls(tau, BaseFourier(tau, M, pesos_tau).Phi, pesos_tau, **kw)

    @classmethod
    def con_fpca(cls, tau, Y_ent, M: int | None = None, varianza: float = 0.9,
                 max_componentes: int = 5, pesos_tau=None, **kw) -> "FGARCH11":
        """Modelo con base de autofunciones de D_n, la covarianza empírica de los cuadrados (3.8).

        Con `M` se fija el número de autofunciones; sin `M`, es el menor que explica la proporción
        `varianza` de la variabilidad de y². Las autofunciones tienen signos y sigma² = Phi s puede
        salir <= 0 donde Phi < 0; por eso el intercepto por defecto es delta~
        (`intercepto="media"`), que ancla la media de largo plazo a la curva media de y².

        Parámetros
        ----------
        tau : array-like (G,) o Dominio
            Grilla de τ, o el `Dominio` que ya trae su ponderación.
        Y_ent : array-like (T, G)
            Curvas de innovación de entrenamiento.
        M : int o None, por defecto None
            Número de autofunciones; None lo elige con `varianza`.
        varianza : float, por defecto 0.9
            Proporción de varianza de y² a explicar, en (0, 1].
        max_componentes : int, por defecto 5
            Tope de M cuando se elige por varianza.
        pesos_tau : array-like (G,) o None, por defecto None
            Ponderación no negativa de las regiones de τ; None es uniforme.
        **kw : dict
            Opciones del constructor.

        Devuelve
        --------
        FGARCH11
            Modelo sin ajustar, con `lam_fpca_` (autovalores) y `varianza_fpca_` (proporción
            acumulada).

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - M entre 1 y min(T, G) (ValueError).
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
        """Construye el modelo con la base indicada por nombre.

        Parámetros
        ----------
        tau : array-like (G,) o Dominio
            Grilla de τ, o el `Dominio` que ya trae su ponderación.
        base : {"bspline", "fourier", "fpca"}
            Base de proyección.
        M : int o None, por defecto None
            Número de funciones; None sólo sirve con "fpca".
        Y_ent : array-like (T, G) o None, por defecto None
            Curvas de entrenamiento; obligatorias con "fpca".
        **kw : dict
            Opciones del constructor correspondiente.

        Devuelve
        --------
        FGARCH11
            Modelo sin ajustar.

        Restricciones
        -------------
        - ValueError si `base` no es válida o falta `Y_ent` con "fpca".
        """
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
        """Gemela escalar: sigma_t²(τ) = kappa(τ) s_t, con kappa la media de y² en entrenamiento.

        Es un FGARCH con M = 1: la varianza cambia de nivel, pero no de forma.

        Parámetros
        ----------
        tau : array-like (G,) o Dominio
            Grilla de τ, o el `Dominio` que ya trae su ponderación.
        Y_ent : array-like (T, G)
            Curvas de innovación de entrenamiento.
        pesos_tau : array-like (G,) o None, por defecto None
            Ponderación no negativa de las regiones de τ; None es uniforme.
        **kw : dict
            Opciones del constructor.

        Devuelve
        --------
        FGARCH11
            Modelo sin ajustar, con una sola función de base.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Las curvas no pueden ser todas nulas.
        """
        kappa = np.mean(curvas(Y_ent, np.size(getattr(tau, "tau", tau))) ** 2, axis=0)
        return cls(tau, kappa / max(kappa.max(), 1e-300), pesos_tau, **kw)

    @property
    def M(self) -> int:
        """Número de funciones de la base.

        Devuelve
        --------
        int
            Columnas de Phi.

        Restricciones
        -------------
        - Sólo lectura.
        """
        return self.Phi.shape[1]

    # ---------- coordenadas ----------
    def proyectar_cuadrados(self, Y) -> np.ndarray:
        """Proyecciones de los cuadrados, u_t = <y_t², φ>.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.

        Devuelve
        --------
        np.ndarray (n, M)
            Una fila por día.

        Restricciones
        -------------
        - Y debe tener G columnas (ValueError) y ningún NaN; los NaN no se validan.
        """
        return (curvas(Y, self.tau.size) ** 2 * self.w) @ self.Phi

    def proyectar_exogena(self, Y, Z) -> np.ndarray:
        """Proyecciones de la exógena, normalizadas por su media de entrenamiento.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        Z : array-like (n, G) o None
            Curva exógena, una fila por curva de Y; sólo se usa en el FGARCH-X.

        Devuelve
        --------
        np.ndarray (n, M)
            z_t; ceros si el modelo no usa exógena.

        Restricciones
        -------------
        - Con exógena, Z es obligatoria, no negativa y con una fila por curva de Y (ValueError).
        """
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
        """Estima los parámetros, el piso y los cuantiles de eps con el entrenamiento.

        Parámetros
        ----------
        Y : array-like (T, G)
            Curvas de innovación (media cero) del entrenamiento, en orden temporal.
        Z : array-like (T, G) o None, por defecto None
            Curva exógena de entrenamiento; obligatoria si `exogena`.

        Devuelve
        --------
        FGARCH11
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Al menos 10 curvas (ValueError).
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Y debe tener G columnas (ValueError) y ningún NaN; los NaN no se validan.
        - Avisa (no falla) si la persistencia es >= 1, si el exponente de Lyapunov "producto" es >=
          0 o si el optimizador no converge.
        """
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
        """Reemplaza el intercepto MCO por delta~ = ybar2 - (alpha + beta) ybar2 (paper, sec. 4.1).

        La parte de delta~ dentro del espacio de la base pasa a `d_`; la ortogonal queda en
        `delta_fuera_` y se suma a toda varianza. Así la media de largo plazo del modelo reproduce
        la curva media de y² del entrenamiento.

        Parámetros
        ----------
        Y : np.ndarray (T, G)
            Curvas de entrenamiento.
        U : np.ndarray (T, M)
            Proyecciones de sus cuadrados.

        Devuelve
        --------
        None
            Actualiza `d_` y `delta_fuera_`.

        Restricciones
        -------------
        - Requiere `A_` y `B_` ya estimadas; no considera la exógena.
        - delta~ puede ser negativo en algún τ si la persistencia es alta.
        """
        ubar = U.mean(axis=0)
        delta = (Y**2).mean(axis=0) - self.Phi @ ((self.A_ + self.B_) @ ubar)
        self.d_ = np.linalg.solve(self.gram_, self.Phi.T @ (self.w * delta))
        self.delta_fuera_ = delta - self.Phi @ self.d_

    # ---------- filtrado y pronostico ----------
    def _coef_un_paso(self, Y, Z=None) -> np.ndarray:
        """Coeficientes s_{t | t-1} de la varianza, con el pronóstico de la curva siguiente.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        Z : array-like (n, G) o None, por defecto None
            Curva exógena, una fila por curva de Y; sólo se usa en el FGARCH-X.

        Devuelve
        --------
        np.ndarray (n + 1, M)
            Fila t: s_{t | t-1}; la fila n es la curva siguiente a la última.

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - El filtro siempre arranca en `u0_` y `z0_`, los promedios de entrenamiento.
        """
        if self.d_ is None:
            raise RuntimeError("Ajustar el modelo antes de filtrar.")
        U, Zx = self.proyectar_cuadrados(Y), self.proyectar_exogena(Y, Z)
        S, _ = filtrar(self.d_, self.A_, self.B_, self.C_, self.gram_,
                       np.vstack([U, U[-1:]]), np.vstack([Zx, Zx[-1:]]), self.u0_, self.z0_)
        return S

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        """Varianza condicional a un paso de cada día observado.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        Z : array-like (n, G) o None, por defecto None
            Curva exógena, una fila por curva de Y; sólo se usa en el FGARCH-X.

        Devuelve
        --------
        np.ndarray (n, G)
            Fila t: sigma²_{t | t-1}, no menor que `piso_`.

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - Los parámetros quedan fijos: sólo se filtra, con información hasta t - 1.
        """
        cruda = self._coef_un_paso(Y, Z)[:-1] @ self.Phi.T + self.delta_fuera_
        return np.maximum(cruda, self.piso_)

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        """Pronóstico iterado de la varianza a h pasos desde cada día.

        Para h > 1 reemplaza los cuadrados futuros por su esperanza y la exógena por su media de
        entrenamiento.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).
        Z : array-like (n, G) o None, por defecto None
            Curva exógena, una fila por curva de Y; sólo se usa en el FGARCH-X.

        Devuelve
        --------
        np.ndarray (n, G)
            Fila t: sigma²_{t+h | t}, no menor que `piso_`.

        Restricciones
        -------------
        - `h` >= 1 (ValueError).
        - El modelo debe estar ajustado (RuntimeError).
        """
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
        """Radio espectral de (A + B) Gram.

        Devuelve
        --------
        float
            < 1 para estacionariedad en covarianza de v_t.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - No basta para la estacionariedad si eps tiene colas pesadas: revisar
          `exponente_lyapunov`.
        """
        return float(np.max(np.abs(np.linalg.eigvals((self.A_ + self.B_) @ self.gram_))))

    def exponente_lyapunov(self, metodo: str = "hs") -> float:
        """Exponente de Lyapunov del operador aleatorio alpha(τ,s) eps_t²(s) + beta(τ,s).

        La esperanza se aproxima con los eps de entrenamiento.

          "hs"        E log ||gamma_0||_S con la norma de Hilbert-Schmidt: la condición (2.1) del
                      Teorema 2.1 del paper (< 0 basta para una solución estrictamente
                      estacionaria). Es suficiente, no necesaria, y con eps rugoso es muy
                      conservadora: ||alpha eps²||_S crece con sqrt(E eps⁴) aunque la integral
                      promedie el ruido.
          "producto"  exponente superior: crecimiento medio de ||gamma_t ... gamma_1 x|| con los
                      eps de entrenamiento (iteración de un vector en las M coordenadas de la
                      base, donde vive el rango de gamma). Es el que decide estacionariedad;
                      siempre <= "hs".

        Parámetros
        ----------
        metodo : {"hs", "producto"}, por defecto 'hs'
            Norma con que se mide el crecimiento.

        Devuelve
        --------
        float
            Exponente; < 0 indica estacionariedad (-inf si el producto se anula).

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - ValueError si `metodo` no es válido.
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
        """Intercepto delta(τ) de la varianza en la grilla.

        Devuelve
        --------
        np.ndarray (G,)
            Incluye la parte fuera de la base (`delta_fuera_`).

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.Phi @ self.d_ + self.delta_fuera_

    def nucleo_alpha(self) -> np.ndarray:
        """Núcleo alpha(τ, s) en la grilla: reacción a los cuadrados de ayer.

        Devuelve
        --------
        np.ndarray (G, G)
            Fila τ (varianza de hoy), columna s (cuadrado de ayer).

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.Phi @ self.A_ @ self.Phi.T

    def nucleo_beta(self) -> np.ndarray:
        """Núcleo beta(τ, s) en la grilla: persistencia de la varianza.

        Devuelve
        --------
        np.ndarray (G, G)
            Fila τ (varianza de hoy), columna s (varianza de ayer).

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.Phi @ self.B_ @ self.Phi.T

    def nucleo_gamma(self) -> np.ndarray:
        """Núcleo gamma(τ, s) de la exógena en la grilla.

        Devuelve
        --------
        np.ndarray (G, G)
            En unidades de Z normalizada por su media de entrenamiento; ceros sin exógena.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.Phi @ self.C_ @ self.Phi.T

    def n_parametros(self) -> int:
        """Número de parámetros de la recursión.

        Devuelve
        --------
        int
            M + 2M², o M + 3M² con exógena.

        Restricciones
        -------------
        - No cuenta `delta_fuera_` ni descuenta los parámetros que quedan en la cota cero.
        """
        return self.M + (3 if self.exogena else 2) * self.M**2
