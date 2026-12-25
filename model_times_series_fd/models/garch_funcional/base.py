"""Interfaz comun de los modelos de varianza condicional funcional.

Todo modelo entrega sigma^2_{t+h | t}(tau) con informacion hasta t y bandas
0 + sigma * cuantiles de eps = y / sigma, calibrados en entrenamiento.

Funciones
---------
- `curvas(Y, G)`: valida Y como matriz (n, G) de floats; una curva suelta (G,) pasa a (1, G).

Clases
------
- `ModeloVarianza`: interfaz común de los modelos de varianza condicional funcional.
    - `pronostico_varianza(Y, ...)`: pronostica la varianza a h pasos desde cada día (lo define
      cada subclase).
    - `varianza_en_muestra(Y, ...)`: calcula la varianza condicional a un paso de cada día (lo
      define cada subclase).
    - `intervalos(Y, ...)`: calcula las bandas: sigma por los cuantiles de eps de entrenamiento.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio

__all__ = ["ModeloVarianza", "curvas"]


def curvas(Y, G: int) -> np.ndarray:
    """Y como matriz (n, G) de floats; una curva suelta (G,) pasa a (1, G).

    Parámetros
    ----------
    Y : array-like (n, G) o (G,)
        Curvas a validar.
    G : int
        Puntos de la grilla.

    Devuelve
    --------
    np.ndarray (n, G)
        Las curvas como floats.

    Restricciones
    -------------
    - ValueError si el número de columnas no es G. No revisa NaN ni infinitos.
    """
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[None, :]
    if Y.ndim != 2 or Y.shape[1] != G:
        raise ValueError(f"Y debe ser (n, {G}); recibido {Y.shape}.")
    return Y


class ModeloVarianza:
    """Interfaz común de los modelos de varianza condicional funcional.

    Las subclases definen `ajustar`, `varianza_en_muestra` y `pronostico_varianza`; la clase aporta
    las bandas.

    Modelo
    ------
    y_t(τ) = sigma_t(τ) eps_t(τ), con sigma_t²(τ) función de la información hasta t - 1.

    Supuestos
    ---------
    - Las curvas tienen media condicional cero: son innovaciones, no la serie original.
    - y_t = sigma_t eps_t, con eps_t independientes e idénticamente distribuidas y E[eps_t(τ)²] =
      1.

    Parámetros del modelo
    ---------------------
    - Los de cada subclase, más los cuantiles de eps, que salen del entrenamiento.

    Ajuste
    ------
    Lo define cada subclase; al final llama a `_calibrar` con las varianzas de entrenamiento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    dominio, tau, w : Dominio, np.ndarray (G,), np.ndarray (G,)
        Grilla y pesos de cuadratura.
    E_ent_ : np.ndarray (T, G) o None
        Innovaciones estandarizadas de entrenamiento; None sin ajustar.

    Restricciones
    -------------
    - Las curvas deben venir sin su media condicional: la banda se centra en cero.
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    """

    def __init__(self, tau, pesos_tau=None):
        """Guarda la grilla y deja el modelo sin ajustar.

        Parámetros
        ----------
        Los de la clase (ver `ModeloVarianza`).

        Restricciones
        -------------
        - ValueError si la grilla o la ponderación no son válidas.
        """
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        self.E_ent_ = None

    # ---------- a implementar ----------
    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        """Pronóstico de la varianza a h pasos desde cada día.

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
            Fila t: sigma²_{t+h | t}, con información Y[0..t] (y Z[0..t]).

        Restricciones
        -------------
        - NotImplementedError en la clase base; lo define cada subclase.
        """
        raise NotImplementedError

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
            Fila t: sigma²_{t | t-1}; la primera usa el arranque del modelo.

        Restricciones
        -------------
        - NotImplementedError en la clase base; lo define cada subclase.
        """
        raise NotImplementedError

    # ---------- comun ----------
    def _calibrar(self, Y, S2) -> None:
        """Guarda las innovaciones estandarizadas de entrenamiento, eps = y / sigma.

        Parámetros
        ----------
        Y : np.ndarray (T, G)
            Curvas de entrenamiento.
        S2 : np.ndarray (T, G)
            Varianza condicional de esos mismos días.

        Devuelve
        --------
        None
            Deja `E_ent_`.

        Restricciones
        -------------
        - S2 estrictamente positiva; no se valida.
        """
        self.E_ent_ = Y / np.sqrt(S2)

    def intervalos(self, Y, h: int = 1, nivel: float = 0.95, tipo: str = "puntual", Z=None):
        """Bandas de Y_{t+h} desde cada fila t: sigma por cuantiles de eps.

        Los cuantiles son los de los eps de entrenamiento a un paso; para h > 1 es una
        aproximación. tipo="simultaneo": m(τ) ± c s(τ), con c el cuantil `nivel` de max_τ |eps - m|
        / s.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).
        nivel : float, por defecto 0.95
            Cobertura nominal, en (0, 1).
        tipo : {"puntual", "simultaneo"}, por defecto 'puntual'
            Tipo de banda.
        Z : array-like (n, G) o None, por defecto None
            Curva exógena, una fila por curva de Y; sólo se usa en el FGARCH-X.

        Devuelve
        --------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            (pred, li, ls), cada uno (n, G); pred = 0 (media nula).

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - `nivel` en (0, 1) y `tipo` válido (ValueError).
        - Supone que eps tiene la misma distribución en entrenamiento y en la prueba.
        """
        if self.E_ent_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir intervalos.")
        if not 0 < nivel < 1:
            raise ValueError("nivel debe estar en (0, 1).")
        sd = np.sqrt(self.pronostico_varianza(Y, h, Z))
        E, a = self.E_ent_, 1.0 - nivel
        if tipo == "puntual":
            lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0)
        elif tipo == "simultaneo":
            m = E.mean(axis=0)
            s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
            c = np.quantile(np.max(np.abs(E - m) / s, axis=1), nivel)
            lo, hi = m - c * s, m + c * s
        else:
            raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
        return np.zeros_like(sd), sd * lo, sd * hi
