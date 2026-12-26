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

Funciones
---------
- `penalizacion_curvatura(dominio)`: arma la matriz P de la penalización de curvatura.
- `seleccionar_canonico(X, tau, ...)`: elige (k, suavidad) por RMSE_F en validación hacia adelante.

Clases
------
- `FARCanonico`: FAR de rango k sobre las primeras correlaciones canónicas funcionales; hereda los
  métodos de `FARGrilla`.
"""

from __future__ import annotations

import itertools

import numpy as np

from ....utils.quadrature import como_dominio
from ..comun import FARGrilla, fijar_signo, raiz_inversa, seleccionar_por_validacion

__all__ = ["FARCanonico", "seleccionar_canonico", "penalizacion_curvatura"]

_ESCALAS = ("traza", "absoluta")


def penalizacion_curvatura(dominio) -> np.ndarray:
    """Matriz P de la penalización de curvatura en coordenadas z.

    Cumple z' P z = ∫ b''(τ)² dτ para b = z / sqrt(w): segunda diferencia en los nodos interiores,
    integrada con los pesos del dominio.

    Parámetros
    ----------
    dominio : Dominio
        Grilla y pesos de cuadratura.

    Devuelve
    --------
    np.ndarray (G, G)
        Matriz simétrica semidefinida positiva.

    Restricciones
    -------------
    - Al menos 3 puntos (ValueError), grilla estrictamente creciente y pesos positivos.
    - No penaliza las funciones lineales en τ, que tienen curvatura cero.
    """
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
    """FAR de rango k sobre las primeras correlaciones canónicas funcionales.

    Implementa la interfaz de `comun.FARGrilla`; el problema de autovalores se describe en el
    módulo.

    Modelo
    ------
    FAR(p) de rango reducido basado en la correlación canónica funcional (Leurgans, Moyeed y
    Silverman, 1993): los factores <S_t, b_j> son las combinaciones de la curva de hoy más
    correlacionadas con alguna combinación de la de mañana, y la curva de mañana se regresa sobre
    ellos.

    Supuestos
    ---------
    - El proceso es estacionario y de segundo orden (E||X_t||² finito); en la práctica, radio
      espectral < 1.
    - Los errores eps_t son curvas de media cero, no correlacionadas entre sí ni con el pasado.
    - Todas las curvas están observadas sin faltantes en la misma grilla, a intervalos regulares de
      tiempo.
    - Las direcciones canónicas son suaves: sin penalización la correlación se acerca a 1 con
      direcciones rugosas.

    Parámetros del modelo
    ---------------------
    - k, el número de factores, y `suavidad`, el peso de la penalización de curvatura.
    - b_j (`pesos_`), pesos canónicos; a_j (`cargas_`), coeficientes de la regresión de la curva de
      mañana sobre los factores.

    Ajuste
    ------
    SVD de Gamma_Y,l^{-1/2} F Gamma_l^{-1/2}, con las covarianzas penalizadas, y regresión sobre
    los k primeros factores. (k, suavidad) se eligen con `seleccionar_canonico`.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    k : int, por defecto 1
        Número de factores.
    suavidad : float, por defecto 1.0
        Peso de la penalización de curvatura.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    escala_suavidad : {"traza", "absoluta"}, por defecto 'traza'
        "traza", l = suavidad tr(Gamma_Y) / tr(P); "absoluta", l = suavidad.

    Atributos
    ---------
    importancia_ : np.ndarray
        r_j², la correlación canónica (regularizada) al cuadrado; no es la baja del ECM.
    P_ : np.ndarray (G, G)
        Matriz de penalización.
    suavidad_efectiva_ : float
        El l usado, ya en la escala de los datos.

    Restricciones
    -------------
    - `k` >= 1, `suavidad` >= 0 y `escala_suavidad` admitida (ValueError).
    - G >= 3, por la segunda diferencia.
    - Con `suavidad` = 0 no hay regularización: con G grande frente a T las correlaciones tienden a
      1.
    """

    metodo = "cca"
    _parametros = ("k", "suavidad")

    def __init__(self, tau, k: int = 1, suavidad: float = 1.0, rezagos=1, pesos_tau=None, *,
                 escala_suavidad: str = "traza"):
        """Valida la configuración y arma la matriz de penalización.

        Parámetros
        ----------
        Los de la clase (ver `FARCanonico`).

        Restricciones
        -------------
        - ValueError si `k`, `suavidad` o `escala_suavidad` no son válidos, o si G < 3.
        """
        super().__init__(tau, k, rezagos, pesos_tau)
        if suavidad < 0:
            raise ValueError("suavidad debe ser >= 0.")
        if escala_suavidad not in _ESCALAS:
            raise ValueError(f"escala_suavidad debe ser uno de {_ESCALAS}; "
                             f"recibido {escala_suavidad!r}.")
        self.suavidad, self.escala_suavidad = float(suavidad), escala_suavidad
        self.P_ = penalizacion_curvatura(self.dominio)

    def _operador(self) -> np.ndarray:
        """Estima el operador por correlación canónica penalizada.

        Devuelve
        --------
        np.ndarray (G * nrez, G)
            La matriz `B_`; deja además `suavidad_efectiva_`.

        Restricciones
        -------------
        - Requiere las coordenadas que deja `ajustar`.
        - k se recorta al rango numérico de F.
        """
        Gam, F = self._recordar(("momentos",), self._momentos)

        def direcciones():
            Z = self._Z
            Gy = Z.T @ Z / Z.shape[0]
            lam = self.suavidad * (np.trace(Gy) / np.trace(self.P_)
                                   if self.escala_suavidad == "traza" else 1.0)
            Ry = raiz_inversa(Gy + lam * self.P_)
            Rs = raiz_inversa(Gam + lam * np.kron(np.eye(len(self.rezagos_)), self.P_))
            _, r, Xt = np.linalg.svd(Ry @ F @ Rs, full_matrices=False)
            return Rs @ Xt.T, r, self._rango(F), lam            # pesos canonicos b_j

        B, r, rango, lam = self._recordar((self.suavidad,), direcciones)
        Bk = fijar_signo(B[:, :min(self.k, rango)])
        Ak = F @ Bk @ np.linalg.pinv(Bk.T @ Gam @ Bk, hermitian=True)
        self.suavidad_efectiva_ = float(lam)
        self._guardar(Bk, Ak, r**2)
        return Bk @ Ak.T

    def _clon(self) -> "FARCanonico":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        FARCanonico
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return FARCanonico(self.dominio, self.k, self.suavidad, self.rezagos_,
                           escala_suavidad=self.escala_suavidad)

    def _candidato(self):
        """Clave del modelo en `Seleccion.errores`.

        Devuelve
        --------
        tuple[int, float]
            (k, suavidad).

        Restricciones
        -------------
        - Usa el k pedido, no el rango efectivo `d_`.
        """
        return (self.k, self.suavidad)

    def _estimador(self) -> str:
        """Nombre del estimador del operador, para `resumen`.

        Devuelve
        --------
        str
            "canonico".

        Restricciones
        -------------
        - Sólo descriptivo.
        """
        return "canonico"

    def _resumen_propio(self) -> dict:
        """Entradas de `resumen` propias de la CCA.

        Devuelve
        --------
        dict
            k, suavidad y escala_suavidad.

        Restricciones
        -------------
        - k es el pedido; el efectivo es `d` en el resumen.
        """
        return {"k": self.k, "suavidad": self.suavidad, "escala_suavidad": self.escala_suavidad}


def seleccionar_canonico(X, tau, ks=(1, 2, 3), suavidades=(1e-4, 1e-2, 1.0, 1e2, 1e4),
                         rezagos=1, frac_val: float = 0.2, pesos_tau=None, *, pliegues: int = 1,
                         h_val=1, escala_suavidad: str = "traza",
                         pliegue=None, exogenas=None) -> tuple[dict, "Seleccion"]:
    """Elige (k, suavidad) por RMSE_F en validación hacia adelante.

    Con lo que devuelve, `FARCanonico(dominio, **elegido).ajustar(X, seleccion)` arma el modelo.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    ks : iterable de int, por defecto (1, 2, 3)
        Valores de k a probar.
    suavidades : iterable de float, por defecto (0.0001, 0.01, 1.0, 100.0, 10000.0)
        Valores de `suavidad` a probar.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    h_val : int o tuple[int, ...], por defecto 1
        Horizonte de la validación; con varios se promedian los RMSE_F.
    escala_suavidad : {"traza", "absoluta"}, por defecto 'traza'
        Escala de la penalización (ver `FARCanonico`).
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Exógenas de los mismos días que X; pasarlas también al ajustar el elegido.

    Devuelve
    --------
    tuple[dict, Seleccion]
        (argumentos del elegido, `Seleccion` con errores {(k, suavidad): RMSE_F}).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - ValueError si ningún candidato es ajustable. En un empate gana el primero, en el orden de
      `ks`.
    - El costo crece con el número de combinaciones y de pliegues.
    """
    dom, memoria = como_dominio(tau, pesos_tau), {}

    def construir(c):
        modelo = FARCanonico(dom, c[0], c[1], rezagos, escala_suavidad=escala_suavidad)
        modelo._memoria = memoria                       # lo que no depende de k se calcula una vez
        return modelo

    (k, lam), sel = seleccionar_por_validacion(
        X, dom, construir,
        itertools.product(ks, suavidades), "prediccion", ("k", "suavidad"), frac_val, pliegues,
        h_val, pliegue, exogenas)
    return ({"k": k, "suavidad": lam, "rezagos": rezagos, "escala_suavidad": escala_suavidad},
            sel)
