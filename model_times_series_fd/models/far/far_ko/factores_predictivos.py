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

Funciones
---------
- `seleccionar_factores(X, tau, ...)`: elige (k, alpha) por RMSE_F en validación hacia adelante.

Clases
------
- `FactoresPredictivos`: FAR de rango k con factores predictivos (Kargin y Onatski, 2008); hereda
  los métodos de `FARGrilla`.
    - `varianza_explicada()`: nombre anterior de `proporcion_explicada`.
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
    """FAR de rango k con factores predictivos (Kargin y Onatski, 2008).

    Implementa la interfaz de `comun.FARGrilla`; las fórmulas se describen en el módulo.

    Modelo
    ------
    FAR(p) de rango reducido cuyo operador minimiza el error de predicción a un paso, en vez de
    retener las direcciones de mayor varianza:
        Psi_k = argmin_{rango(Psi) <= k} E || X_{t+1} - mu - Psi (X_t - mu) ||².

    Supuestos
    ---------
    - El proceso es estacionario y de segundo orden (E||X_t||² finito); en la práctica, radio
      espectral < 1.
    - Los errores eps_t son curvas de media cero, no correlacionadas entre sí ni con el pasado.
    - Todas las curvas están observadas sin faltantes en la misma grilla, a intervalos regulares de
      tiempo.
    - Pocas combinaciones de la curva de hoy bastan para predecir la de mañana.

    Parámetros del modelo
    ---------------------
    - k, el número de factores, y `alpha`, la regularización (ridge) de la covarianza.
    - b_j (`pesos_`), la combinación de la curva de hoy que forma cada factor; a_j (`cargas_`), la
      curva que suma cada factor al pronóstico.

    Ajuste
    ------
    SVD de F Gamma_alpha^{-1/2}: b_j = Gamma_alpha^{-1/2} x_j y a_j = F b_j. Con "rrr_ridge",
    regresión ridge y rango reducido sobre los ajustados. (k, alpha) se eligen con
    `seleccionar_factores`.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    k : int, por defecto 1
        Número de factores.
    alpha : float, por defecto 0.01
        Regularización de la covarianza.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    estimador : {"kargin_onatski", "rrr_ridge"}, por defecto 'kargin_onatski'
        El del paper, o el anterior del paquete, para reproducir corridas viejas.
    escala_alpha : {"traza", "absoluta"}, por defecto 'traza'
        "traza", alpha relativo a tr(Gamma) / dim; "absoluta", alpha tal cual.

    Atributos
    ---------
    importancia_ : np.ndarray
        sigma_j², la baja del ECM a un paso de cada factor (exacta en la muestra con alpha = 0).
    direcciones_ : np.ndarray (d, G)
        Cargas con norma uno.

    Restricciones
    -------------
    - `k` >= 1, `alpha` >= 0, `estimador` y `escala_alpha` admitidos (ValueError).
    - Con `alpha` = 0 y covarianza singular se usa una seudoinversa; "rrr_ridge" puede fallar con
      LinAlgError.
    - El alpha del paper está en la escala absoluta de sus datos: no se traslada a la relativa.
    """

    metodo = "ko"
    _parametros = ("k", "alpha")

    def __init__(self, tau, k: int = 1, alpha: float = 1e-2, rezagos=1, pesos_tau=None, *,
                 estimador: str = "kargin_onatski", escala_alpha: str = "traza"):
        """Valida y guarda la configuración.

        Parámetros
        ----------
        Los de la clase (ver `FactoresPredictivos`).

        Restricciones
        -------------
        - ValueError si `k`, `alpha`, `estimador` o `escala_alpha` no son válidos.
        """
        super().__init__(tau, k, rezagos, pesos_tau)
        if alpha < 0:
            raise ValueError("alpha debe ser >= 0.")
        if estimador not in ESTIMADORES:
            raise ValueError(f"estimador debe ser uno de {ESTIMADORES}; recibido {estimador!r}.")
        if escala_alpha not in _ESCALAS:
            raise ValueError(f"escala_alpha debe ser uno de {_ESCALAS}; recibido {escala_alpha!r}.")
        self.alpha = float(alpha)
        self.estimador, self.escala_alpha = estimador, escala_alpha

    def _operador(self) -> np.ndarray:
        """Estima el operador con el estimador elegido.

        Devuelve
        --------
        np.ndarray (G * nrez, G)
            La matriz `B_`.

        Restricciones
        -------------
        - Requiere las coordenadas que deja `ajustar`.
        - En "kargin_onatski", k se recorta al rango numérico de F.
        """
        if self.estimador == "rrr_ridge":
            return self._rrr()
        Gam, F = self._recordar(("momentos",), self._momentos)

        def direcciones():
            dim = Gam.shape[0]
            alpha = self.alpha * (np.trace(Gam) / dim if self.escala_alpha == "traza" else 1.0)
            R = raiz_inversa(Gam + alpha * np.eye(dim))
            _, s, Xt = np.linalg.svd(F @ R, full_matrices=False)
            return R @ Xt.T, s, self._rango(F)          # b_j = Gamma_alpha^{-1/2} x_j

        B, s, rango = self._recordar((self.alpha,), direcciones)
        Bk = fijar_signo(B[:, :min(self.k, rango)])
        Ak = F @ Bk                                     # a_j = F b_j
        self._guardar(Bk, Ak, s**2)
        return Bk @ Ak.T

    def _rrr(self) -> np.ndarray:
        """Estimador anterior ("rrr_ridge"), con la misma aritmética de siempre.

        Ridge y luego rango reducido sobre los valores ajustados.

        Devuelve
        --------
        np.ndarray (G * nrez, G)
            La matriz `B_`; deja además `s_`, los valores singulares.

        Restricciones
        -------------
        - Al menos 2 ecuaciones (ValueError).
        - No cambiarlo: existe para reproducir corridas viejas.
        """
        Z, L, m = self._Z, self.rezagos_, self.m
        origenes = np.arange(m - 1, Z.shape[0] - 1)
        if origenes.size < 2:
            raise ValueError("Muy pocas curvas de entrenamiento.")
        D = np.hstack([Z[origenes + 1 - i] for i in L])
        Y = Z[origenes + 1]
        DtD = D.T @ D
        lam = (self.alpha * np.trace(DtD) / DtD.shape[0] if self.escala_alpha == "traza"
               else self.alpha * D.shape[0])
        B = np.linalg.solve(DtD + lam * np.eye(DtD.shape[0]), D.T @ Y)
        _, s, Vt = np.linalg.svd(D @ B, full_matrices=False)
        k = min(self.k, Vt.shape[0])
        Vk = Vt[:k].T
        self.s_ = s
        self._guardar(B @ Vk, Vk, s**2 / D.shape[0])
        self.direcciones_ = self.cargas_                    # V_k ya tiene norma uno
        return B @ Vk @ Vk.T

    def varianza_explicada(self) -> float:
        """Nombre anterior de `proporcion_explicada`.

        Devuelve
        --------
        float
            sum_{j<=d} sigma_j² / sum_j sigma_j².

        Restricciones
        -------------
        - El modelo debe estar ajustado. En código nuevo, usar `proporcion_explicada`.
        """
        return self.proporcion_explicada()

    def _clon(self) -> "FactoresPredictivos":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        FactoresPredictivos
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return FactoresPredictivos(self.dominio, self.k, self.alpha, self.rezagos_,
                                   estimador=self.estimador, escala_alpha=self.escala_alpha)

    def _candidato(self):
        """Clave del modelo en `Seleccion.errores`.

        Devuelve
        --------
        tuple[int, float]
            (k, alpha).

        Restricciones
        -------------
        - Usa el k pedido, no el rango efectivo `d_`.
        """
        return (self.k, self.alpha)

    def _estimador(self) -> str:
        """Nombre del estimador del operador, para `resumen`.

        Devuelve
        --------
        str
            "kargin_onatski" o "rrr_ridge".

        Restricciones
        -------------
        - Sólo descriptivo.
        """
        return self.estimador

    def _resumen_propio(self) -> dict:
        """Entradas de `resumen` propias de KO.

        Devuelve
        --------
        dict
            k, alpha y escala_alpha.

        Restricciones
        -------------
        - k es el pedido; el efectivo es `d` en el resumen.
        """
        return {"k": self.k, "alpha": self.alpha, "escala_alpha": self.escala_alpha}


def seleccionar_factores(X, tau, ks=(1, 2, 3), alphas=(1e-3, 1e-2, 1e-1, 1.0), rezagos=1,
                         frac_val: float = 0.2, pesos_tau=None, *, pliegues: int = 1,
                         h_val=1, estimador: str = "kargin_onatski",
                         escala_alpha: str = "traza", pliegue=None,
                         exogenas=None) -> tuple[dict, "Seleccion"]:
    """Elige (k, alpha) por RMSE_F en validación hacia adelante.

    Con lo que devuelve, `FactoresPredictivos(dominio, **elegido).ajustar(X, seleccion)` arma el
    modelo elegido.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    ks : iterable de int, por defecto (1, 2, 3)
        Valores de k a probar.
    alphas : iterable de float, por defecto (0.001, 0.01, 0.1, 1.0)
        Valores de `alpha` a probar.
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
    estimador : {"kargin_onatski", "rrr_ridge"}, por defecto 'kargin_onatski'
        Estimador del operador (ver `FactoresPredictivos`).
    escala_alpha : {"traza", "absoluta"}, por defecto 'traza'
        Escala de `alpha`.
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Exógenas de los mismos días que X; pasarlas también al ajustar el elegido.

    Devuelve
    --------
    tuple[dict, Seleccion]
        (argumentos del elegido, `Seleccion` con errores {(k, alpha): RMSE_F}).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - ValueError si ningún candidato es ajustable. En un empate gana el primero, en el orden de
      `ks`.
    - El costo crece con el número de combinaciones y de pliegues.
    """
    dom, memoria = como_dominio(tau, pesos_tau), {}

    def construir(c):
        modelo = FactoresPredictivos(dom, c[0], c[1], rezagos, estimador=estimador,
                                     escala_alpha=escala_alpha)
        modelo._memoria = memoria                       # lo que no depende de k se calcula una vez
        return modelo

    (k, a), sel = seleccionar_por_validacion(
        X, dom, construir,
        itertools.product(ks, alphas), "prediccion", ("k", "alpha"), frac_val, pliegues, h_val,
        pliegue, exogenas)
    return ({"k": k, "alpha": a, "rezagos": rezagos, "estimador": estimador,
             "escala_alpha": escala_alpha}, sel)
