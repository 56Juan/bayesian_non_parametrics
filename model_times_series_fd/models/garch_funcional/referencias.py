"""Referencias de varianza: homocedastica y EWMA por punto (sin estimacion).

Clases
------
- `VarianzaConstante`: referencia homocedástica: sigma²(τ) es la media de y² en entrenamiento.
    - `ajustar(Y)`: calcula la varianza por punto y calibra los cuantiles.
    - `varianza_en_muestra(Y, ...)`: repite la varianza de entrenamiento en cada día.
    - `pronostico_varianza(Y, ...)`: devuelve la misma varianza a todo horizonte.
- `EWMAFuncional`: referencia EWMA (RiskMetrics) por punto, con factor de decaimiento fijo.
    - `ajustar(Y)`: fija el arranque y calibra los cuantiles con el entrenamiento.
    - `varianza_en_muestra(Y, ...)`: calcula la varianza condicional a un paso de cada día
      observado.
    - `pronostico_varianza(Y, ...)`: pronostica la varianza desde cada día, igual para todo h.
"""

from __future__ import annotations

import numpy as np

from .base import ModeloVarianza, curvas

__all__ = ["VarianzaConstante", "EWMAFuncional"]


class VarianzaConstante(ModeloVarianza):
    """Referencia homocedástica: sigma²(τ) es la media de y² en entrenamiento.

    Modelo
    ------
    y_t(τ) = sigma(τ) eps_t(τ), con una varianza por punto que no cambia en el tiempo.

    Supuestos
    ---------
    - Las curvas tienen media condicional cero: son innovaciones, no la serie original.
    - No hay heterocedasticidad condicional.

    Parámetros del modelo
    ---------------------
    - sigma²(τ) (`s2_`), un valor por punto.

    Ajuste
    ------
    Media por τ de los cuadrados de entrenamiento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    s2_ : np.ndarray (G,)
        Varianza por punto, con piso 1e-300.

    Restricciones
    -------------
    - Las de `ModeloVarianza`.
    """

    def ajustar(self, Y) -> "VarianzaConstante":
        """Calcula la varianza por punto y calibra los cuantiles.

        Parámetros
        ----------
        Y : array-like (T, G)
            Curvas de innovación (media cero) del entrenamiento, en orden temporal.

        Devuelve
        --------
        VarianzaConstante
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Y debe tener G columnas (ValueError) y ningún NaN; los NaN no se validan.
        """
        Y = curvas(Y, self.tau.size)
        self.s2_ = np.maximum(np.mean(Y**2, axis=0), 1e-300)
        self._calibrar(Y, self.varianza_en_muestra(Y))
        return self

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        """Repite la varianza de entrenamiento en cada día.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas; sólo importa cuántas son.
        Z : array-like o None, por defecto None
            Se ignora; está por el contrato de `ModeloVarianza`.

        Devuelve
        --------
        np.ndarray (n, G)
            Vista de sólo lectura con `s2_` en cada fila.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return np.broadcast_to(self.s2_, curvas(Y, self.tau.size).shape)

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        """Pronóstico de la varianza: la misma a todo horizonte.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas; sólo importa cuántas son.
        h : int, por defecto 1
            Se ignora: el pronóstico es el mismo a todo horizonte.
        Z : array-like o None, por defecto None
            Se ignora; está por el contrato de `ModeloVarianza`.

        Devuelve
        --------
        np.ndarray (n, G)
            `s2_` en cada fila, como copia editable.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.varianza_en_muestra(Y).copy()


class EWMAFuncional(ModeloVarianza):
    """Referencia EWMA (RiskMetrics) por punto, sin estimación de la dinámica.

    Modelo
    ------
    Promedio móvil exponencial de los cuadrados, punto por punto:
        sigma_t²(τ) = lam sigma_{t-1}²(τ) + (1 - lam) y_{t-1}²(τ).

    Supuestos
    ---------
    - Las curvas tienen media condicional cero: son innovaciones, no la serie original.
    - Cada punto depende sólo de su propio pasado; la persistencia es 1 (no revierte a una media).

    Parámetros del modelo
    ---------------------
    - `lam`, el factor de decaimiento, fijo (0.94, el valor usual para datos diarios).

    Ajuste
    ------
    Sólo se estima el arranque, la media de y² en entrenamiento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    lam : float, por defecto 0.94
        Factor de decaimiento.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    lam : float
        Factor de decaimiento.
    s0_ : np.ndarray (G,)
        Varianza de arranque por punto, con piso 1e-300.

    Restricciones
    -------------
    - 0 <= lam <= 1; no se valida.
    """

    def __init__(self, tau, lam: float = 0.94, pesos_tau=None):
        """Guarda la grilla y el factor de decaimiento.

        Parámetros
        ----------
        Los de la clase (ver `EWMAFuncional`).

        Restricciones
        -------------
        - `lam` debe ser convertible a float; no se valida su rango.
        """
        super().__init__(tau, pesos_tau)
        self.lam = float(lam)

    def ajustar(self, Y) -> "EWMAFuncional":
        """Fija el arranque y calibra los cuantiles con el entrenamiento.

        Parámetros
        ----------
        Y : array-like (T, G)
            Curvas de innovación (media cero) del entrenamiento, en orden temporal.

        Devuelve
        --------
        EWMAFuncional
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Y debe tener G columnas (ValueError) y ningún NaN; los NaN no se validan.
        """
        Y = curvas(Y, self.tau.size)
        self.s0_ = np.maximum(np.mean(Y**2, axis=0), 1e-300)
        self._calibrar(Y, self.varianza_en_muestra(Y))
        return self

    def _un_paso(self, Y) -> np.ndarray:
        """Recursión completa del EWMA, con el pronóstico del día siguiente al último.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.

        Devuelve
        --------
        np.ndarray (n + 1, G)
            Fila t: sigma²_{t | t-1}; la fila n es el día siguiente.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - Siempre parte de `s0_`, aunque Y no empiece en el entrenamiento.
        """
        Y = curvas(Y, self.tau.size)
        S = np.empty((Y.shape[0] + 1, Y.shape[1]))
        S[0] = self.s0_
        for t in range(Y.shape[0]):
            S[t + 1] = self.lam * S[t] + (1 - self.lam) * Y[t] ** 2
        return np.maximum(S, 1e-300)

    def varianza_en_muestra(self, Y, Z=None) -> np.ndarray:
        """Varianza condicional a un paso de cada día observado.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        Z : array-like o None, por defecto None
            Se ignora; está por el contrato de `ModeloVarianza`.

        Devuelve
        --------
        np.ndarray (n, G)
            Fila t: sigma²_{t | t-1}; la primera es `s0_`.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self._un_paso(Y)[:-1]

    def pronostico_varianza(self, Y, h: int = 1, Z=None) -> np.ndarray:
        """Pronóstico de la varianza desde cada día.

        Parámetros
        ----------
        Y : array-like (n, G)
            Curvas de innovación en orden temporal.
        h : int, por defecto 1
            Se ignora: el pronóstico es el mismo a todo horizonte.
        Z : array-like o None, por defecto None
            Se ignora; está por el contrato de `ModeloVarianza`.

        Devuelve
        --------
        np.ndarray (n, G)
            Fila t: sigma²_{t+1 | t}, igual para todo h.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self._un_paso(Y)[1:]
