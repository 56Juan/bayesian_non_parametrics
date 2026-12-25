"""Persistencia: la referencia que repite una curva observada, con el contrato `ModeloFAR`.

Con el contrato comparte partición, alineación y bandas con los demás modelos, así que la
comparación es con los mismos datos.

Clases
------
- `Ingenuo`: repite la última curva (estacion=1) o la del mismo día de la semana anterior
  (estacion=7).
    - `ajustar(X)`: guarda las curvas de entrenamiento.
    - `predecir(X, ...)`: devuelve la curva observada de la misma fase, para cada origen.
"""

from __future__ import annotations

import numpy as np

from ..far.comun import ModeloFAR, curvas

__all__ = ["Ingenuo"]


class Ingenuo(ModeloFAR):
    """Referencia ingenua: repite una curva observada (persistencia o semanal).

    Modelo
    ------
    X̂_{t+h} = X_{t+h-k}, k = estacion * ceil(h / estacion): la curva más reciente en la misma fase
    de la estación.

    Supuestos
    ---------
    - La curva de mañana se parece a la última (o a la del mismo día de la semana anterior).

    Parámetros del modelo
    ---------------------
    - `estacion`, fija: 1 es persistencia y 7, semanal. No se estima ningún parámetro.

    Ajuste
    ------
    Sólo guarda las curvas de entrenamiento, para calibrar las bandas.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    estacion : int, por defecto 1
        Período en días.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    estacion : int
        Período en días.

    Restricciones
    -------------
    - `estacion` >= 1 (ValueError); se necesitan `estacion` curvas de historia.
    - `nucleo`, `resumen` y `seleccion_` no aplican.
    """

    def __init__(self, tau, estacion: int = 1, pesos_tau=None):
        """Guarda la grilla y la estación, que fija el rezago máximo.

        Parámetros
        ----------
        Los de la clase (ver `Ingenuo`).

        Restricciones
        -------------
        - ValueError si `estacion` < 1.
        """
        super().__init__(tau, pesos_tau, int(estacion))
        self.estacion = int(estacion)

    def _clon(self) -> "Ingenuo":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        Ingenuo
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return Ingenuo(self.dominio, self.estacion)

    def ajustar(self, X) -> "Ingenuo":
        """Guarda las curvas de entrenamiento.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        Ingenuo
            El mismo modelo.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        """
        self.X_ent_ = curvas(X, self.tau.size)
        return self

    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Curva observada de la misma fase, para cada origen.

        Parámetros
        ----------
        X : array-like (n, G)
            Bloque contiguo de curvas en orden temporal, con n >= m.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).

        Devuelve
        --------
        np.ndarray (n - m + 1, G)
            La fila k pronostica la curva h pasos después de X[k + m - 1].

        Restricciones
        -------------
        - Se necesitan al menos m curvas de historia (ValueError).
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        - h >= 1; no se valida.
        """
        k = self.estacion * int(np.ceil(h / self.estacion))
        return self._estado(curvas(X, self.tau.size))[:, k - h]

    def nucleo(self, rezago=None):
        """No definido: la persistencia no tiene núcleo.

        Parámetros
        ----------
        rezago : int o None, por defecto None
            Se ignora.

        Devuelve
        --------
        None
            Nunca devuelve: siempre lanza NotImplementedError.

        Restricciones
        -------------
        - Existe sólo para cumplir el contrato.
        """
        raise NotImplementedError("La persistencia no tiene núcleo.")

    def radio_espectral(self) -> float:
        """Radio espectral, no definido en la persistencia.

        Devuelve
        --------
        float
            NaN.

        Restricciones
        -------------
        - Existe sólo para cumplir el contrato.
        """
        return float("nan")

    def proporcion_explicada(self) -> float:
        """Proporción explicada, no definida en la persistencia.

        Devuelve
        --------
        float
            NaN.

        Restricciones
        -------------
        - Existe sólo para cumplir el contrato.
        """
        return float("nan")
