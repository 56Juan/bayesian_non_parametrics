"""Gemelas escalares del FAR: modelos sin estructura funcional, con el contrato `ModeloFAR`.

Con el contrato comparten partición, alineación y bandas (cuantiles de residuos de
entrenamiento) con el FAR, así que la comparación es con los mismos datos. Las referencias son
la media y el ingenuo; las gemelas T1, T2 y T3 son autorregresiones por MCO, iteradas a h > 1.

Funciones
---------
- `seleccionar_gemelas(X_ent, tau, ...)`: ajusta las referencias y las gemelas T1-T3, con sus
  rezagos elegidos por validación.

Clases
------
- `Media`: referencia que pronostica siempre la curva media de entrenamiento.
    - `ajustar(X)`: calcula la curva media de entrenamiento.
    - `predecir(X, ...)`: repite la curva media, una fila por origen.
- `Ingenuo`: referencia que repite una curva observada: persistencia (estacion=1) o semanal
  (estacion=7).
    - `ajustar(X)`: guarda las curvas de entrenamiento.
    - `predecir(X, ...)`: devuelve la curva observada de la misma fase, para cada origen.
- `T1Nivel`: gemela T1: AR escalar sobre el nivel diario de la curva, ∫X_t.
    - `ajustar(X)`: estima el AR del nivel por MCO.
    - `predecir(X, ...)`: pronostica el nivel, iterado, y lo suma a la curva media.
- `T2UltimoValor`: gemela T2: regresión por τ sobre el último valor del día y sus rezagos.
    - `ajustar(X)`: estima la regresión de cada punto por MCO.
    - `predecir(X, ...)`: pronostica, iterado a h pasos, desde el último valor de cada origen.
- `T3PorPunto`: gemela T3: un AR escalar independiente en cada punto de la grilla.
    - `ajustar(X)`: estima un AR por punto de la grilla.
    - `predecir(X, ...)`: pronostica, iterado a h pasos, punto por punto.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..far.comun import ModeloFAR, curvas, validar_por_prediccion
from ...utils.quadrature import como_dominio

__all__ = ["Media", "Ingenuo", "T1Nivel", "T2UltimoValor", "T3PorPunto", "CANDIDATOS",
           "seleccionar_gemelas"]

CANDIDATOS = {
    "T1": [tuple(range(1, p + 1)) for p in range(1, 8)] + [(1, 7)],
    "T2": [(1,), (1, 7)],
    "T3": [(1,), (1, 7), tuple(range(1, 8)), tuple(range(1, 15))],
}


class _Escalar(ModeloFAR):
    """Base de las gemelas escalares: el contrato `ModeloFAR` sin estructura funcional.

    Comparte con el FAR los residuos, las bandas y la alineación; no tiene núcleo ni operador.

    Modelo
    ------
    Ninguno propio: cada subclase define su regla de pronóstico.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    rezagos : int o iterable de int
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.

    Restricciones
    -------------
    - No instanciar directamente: faltan `ajustar` y `predecir`.
    - `resumen` y `seleccion_` no aplican a las gemelas.
    """

    def nucleo(self, rezago=None):
        """No definido: las gemelas escalares no tienen núcleo funcional.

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
        raise NotImplementedError("Las gemelas escalares no tienen núcleo funcional.")

    def radio_espectral(self) -> float:
        """Radio espectral, no definido en las gemelas.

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
        """Proporción explicada, no definida en las gemelas.

        Devuelve
        --------
        float
            NaN.

        Restricciones
        -------------
        - Existe sólo para cumplir el contrato.
        """
        return float("nan")


def _mco(S, y):
    """MCO con intercepto, y ~ c + S @ phi.

    Parámetros
    ----------
    S : np.ndarray (n, r)
        Regresores, sin la columna de unos.
    y : np.ndarray (n,) o (n, q)
        Respuesta; puede tener varias columnas.

    Devuelve
    --------
    tuple[float o np.ndarray, np.ndarray]
        (c, phi): intercepto y coeficientes (r,) o (r, q).

    Restricciones
    -------------
    - Con regresores colineales da la solución de norma mínima, sin aviso.
    - Sin NaN en S ni en y.
    """
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(S)), S]), y, rcond=None)
    return b[0], b[1:]


def _iterar(E, c, phi, rezagos, h):
    """Autorregresión iterada h pasos.

    Parámetros
    ----------
    E : np.ndarray (n, m, ...)
        Estado de cada origen, con lo más reciente primero.
    c : float o np.ndarray
        Intercepto.
    phi : np.ndarray (r, ...)
        Un coeficiente (o vector) por rezago.
    rezagos : list[int]
        Rezagos, en el orden de `phi`.
    h : int
        Número de pasos.

    Devuelve
    --------
    np.ndarray (n, ...)
        Pronóstico a h pasos de cada origen.

    Restricciones
    -------------
    - m >= max(rezagos) y h >= 1; no se valida (con h = 0 devuelve el último observado).
    """
    for _ in range(h):
        nuevo = c + sum(phi[a] * E[:, i - 1] for a, i in enumerate(rezagos))
        E = np.concatenate([nuevo[:, None], E[:, :-1]], axis=1)
    return E[:, 0]


class Media(_Escalar):
    """Referencia: pronostica siempre la curva media de entrenamiento.

    Modelo
    ------
    X̂_{t+h} = mu, sin dependencia temporal. Es el mínimo que un FAR debe superar.

    Supuestos
    ---------
    - La media es constante en el tiempo y las curvas no son predecibles a partir de su pasado.

    Parámetros del modelo
    ---------------------
    - mu (`mu_`), la curva media.

    Ajuste
    ------
    Promedio por τ de las curvas de entrenamiento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    mu_ : np.ndarray (G,)
        Curva media de entrenamiento.

    Restricciones
    -------------
    - Las del contrato `ModeloFAR`: pesos positivos y G puntos por curva.
    """

    def __init__(self, tau, pesos_tau=None):
        """Guarda la grilla, con un rezago por el contrato.

        Parámetros
        ----------
        Los de la clase (ver `Media`).

        Restricciones
        -------------
        - ValueError si algún peso de cuadratura no es positivo.
        """
        super().__init__(tau, pesos_tau, 1)

    def _clon(self) -> "Media":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        Media
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return Media(self.dominio)

    def ajustar(self, X) -> "Media":
        """Calcula la curva media de entrenamiento.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        Media
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        self.X_ent_ = curvas(X, self.tau.size)
        self.mu_ = self.X_ent_.mean(axis=0)
        return self

    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Repite la curva media, una fila por origen.

        Parámetros
        ----------
        X : array-like (n, G)
            Curvas de origen; sólo importa cuántas son.
        h : int, por defecto 1
            Se ignora: el pronóstico es el mismo a todo horizonte.

        Devuelve
        --------
        np.ndarray (n, G)
            La media en cada fila.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        """
        return np.tile(self.mu_, (curvas(X, self.tau.size).shape[0], 1))


class Ingenuo(_Escalar):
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


class T1Nivel(_Escalar):
    """Gemela T1: autorregresión escalar sobre el nivel diario de la curva.

    Modelo
    ------
    AR sobre y_t = ∫X_t(τ)dτ:
        y_{t+1} = c + sum_i phi_i y_{t+1-i} + e_{t+1},   X̂_{t+h}(τ) = mu(τ) + (ŷ_{t+h} - ȳ).
    Predice el desplazamiento vertical de la curva, no su forma.

    Supuestos
    ---------
    - La forma de la curva es fija y sólo cambia su nivel; el nivel es estacionario con dinámica
      lineal.

    Parámetros del modelo
    ---------------------
    - c y phi_i (`c_`, `phi_`), mu (`mu_`) e ȳ (`ybar_`).

    Ajuste
    ------
    MCO con intercepto del nivel sobre sus rezagos.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del AR: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    mu_ : np.ndarray (G,)
        Curva media.
    ybar_, c_ : float
        Nivel medio e intercepto.
    phi_ : np.ndarray (nrez,)
        Un coeficiente por rezago.

    Restricciones
    -------------
    - Rezagos enteros >= 1; más ecuaciones que nrez + 1 para ajustar.
    """

    def __init__(self, tau, rezagos=1, pesos_tau=None):
        """Guarda la grilla y los rezagos.

        Parámetros
        ----------
        Los de la clase (ver `T1Nivel`).

        Restricciones
        -------------
        - ValueError si los rezagos o los pesos no son válidos.
        """
        super().__init__(tau, pesos_tau, rezagos)

    def _clon(self) -> "T1Nivel":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        T1Nivel
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return T1Nivel(self.dominio, self.rezagos_)

    def ajustar(self, X) -> "T1Nivel":
        """Estima el AR del nivel por MCO.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        T1Nivel
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - T - m > nrez + 1 (ValueError).
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        X = self.X_ent_ = curvas(X, self.tau.size)
        self.mu_ = X.mean(axis=0)
        y = X @ self.w
        self.ybar_ = y.mean()
        o = np.arange(self.m - 1, len(y) - 1)
        if o.size <= len(self.rezagos_) + 1:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        S = np.column_stack([y[o + 1 - i] for i in self.rezagos_])
        self.c_, self.phi_ = _mco(S, y[o + 1])
        return self

    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Pronóstico iterado del nivel, sumado a la curva media.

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
        - El modelo debe estar ajustado y h ser >= 1; no se validan.
        - Se necesitan al menos m curvas de historia (ValueError).
        """
        y = curvas(X, self.tau.size) @ self.w
        yh = _iterar(self._estado(y[:, None])[:, :, 0], self.c_, self.phi_, self.rezagos_, h)
        return self.mu_ + (yh - self.ybar_)[:, None]


class T2UltimoValor(_Escalar):
    """Gemela T2: regresión por τ sobre el último valor del día.

    Modelo
    ------
    Con z_t = X_t(τ_G):
        X_{t+1}(τ) = c(τ) + sum_i phi_i(τ) z_{t+1-i} + e_{t+1}(τ).
    A h > 1 se itera: el último valor de la curva pronosticada es el z del paso siguiente.

    Supuestos
    ---------
    - Todo lo predecible de la curva siguiente está en el último valor observado; relación lineal y
      estable.

    Parámetros del modelo
    ---------------------
    - c(τ) y phi_i(τ), en `coef_`.

    Ajuste
    ------
    MCO con intercepto, con los mismos regresores para todos los puntos.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del AR: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    coef_ : np.ndarray (nrez + 1, G)
        Intercepto y coeficientes por τ.

    Restricciones
    -------------
    - Rezagos enteros >= 1; más ecuaciones que nrez + 1 para ajustar.
    """

    def __init__(self, tau, rezagos=1, pesos_tau=None):
        """Guarda la grilla y los rezagos.

        Parámetros
        ----------
        Los de la clase (ver `T2UltimoValor`).

        Restricciones
        -------------
        - ValueError si los rezagos o los pesos no son válidos.
        """
        super().__init__(tau, pesos_tau, rezagos)

    def _clon(self) -> "T2UltimoValor":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        T2UltimoValor
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return T2UltimoValor(self.dominio, self.rezagos_)

    def ajustar(self, X) -> "T2UltimoValor":
        """Estima la regresión de cada punto sobre el último valor y sus rezagos.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        T2UltimoValor
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - T - m > nrez + 1 (ValueError).
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        X = self.X_ent_ = curvas(X, self.tau.size)
        z = X[:, -1]
        o = np.arange(self.m - 1, len(z) - 1)
        if o.size <= len(self.rezagos_) + 1:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        D = np.column_stack([np.ones(o.size)] + [z[o + 1 - i] for i in self.rezagos_])
        self.coef_, *_ = np.linalg.lstsq(D, X[o + 1], rcond=None)
        return self

    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Pronóstico iterado a h pasos desde el último valor de cada origen.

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
        - El modelo debe estar ajustado y h ser >= 1; no se validan.
        - Se necesitan al menos m curvas de historia (ValueError).
        """
        E = self._estado(curvas(X, self.tau.size)[:, -1:])[:, :, 0]
        for _ in range(h):
            D = np.column_stack([np.ones(len(E))] + [E[:, i - 1] for i in self.rezagos_])
            Y = D @ self.coef_
            E = np.concatenate([Y[:, -1:], E[:, :-1]], axis=1)
        return Y


class T3PorPunto(_Escalar):
    """Gemela T3: un AR escalar independiente en cada punto de la grilla.

    Modelo
    ------
    Para cada τ_g:
        X_{t+1}(τ_g) = c_g + sum_i phi_{i,g} X_{t+1-i}(τ_g) + e_{t+1,g}.
    Equivale a un FAR con operador diagonal: ignora la dependencia entre puntos.

    Supuestos
    ---------
    - Cada punto depende sólo de su propio pasado; cada serie es estacionaria y lineal.

    Parámetros del modelo
    ---------------------
    - c_g y phi_{i,g} (`c_`, `phi_`): (nrez + 1) G en total.

    Ajuste
    ------
    MCO con intercepto, punto por punto.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : int o iterable de int, por defecto (1, 7)
        Rezagos del AR: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    c_ : np.ndarray (G,)
        Intercepto por punto.
    phi_ : np.ndarray (nrez, G)
        Coeficientes por rezago y punto.

    Restricciones
    -------------
    - Rezagos enteros >= 1; más ecuaciones que nrez + 1 para ajustar.
    """

    def __init__(self, tau, rezagos=(1, 7), pesos_tau=None):
        """Guarda la grilla y los rezagos.

        Parámetros
        ----------
        Los de la clase (ver `T3PorPunto`).

        Restricciones
        -------------
        - ValueError si los rezagos o los pesos no son válidos.
        """
        super().__init__(tau, pesos_tau, rezagos)

    def _clon(self) -> "T3PorPunto":
        """Copia sin ajustar con la misma configuración.

        Devuelve
        --------
        T3PorPunto
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return T3PorPunto(self.dominio, self.rezagos_)

    def ajustar(self, X) -> "T3PorPunto":
        """Estima un AR por punto de la grilla.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        T3PorPunto
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - T - m > nrez + 1 (ValueError).
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        X = self.X_ent_ = curvas(X, self.tau.size)
        o = np.arange(self.m - 1, len(X) - 1)
        if o.size <= len(self.rezagos_) + 1:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        G = X.shape[1]
        self.c_, self.phi_ = np.empty(G), np.empty((len(self.rezagos_), G))
        for g in range(G):
            S = np.column_stack([X[o + 1 - i, g] for i in self.rezagos_])
            self.c_[g], self.phi_[:, g] = _mco(S, X[o + 1, g])
        return self

    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Pronóstico iterado a h pasos, punto por punto.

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
        - El modelo debe estar ajustado y h ser >= 1; no se validan.
        - Se necesitan al menos m curvas de historia (ValueError).
        """
        return _iterar(self._estado(curvas(X, self.tau.size)), self.c_, self.phi_,
                       self.rezagos_, h)


_CLASES = {"T1": T1Nivel, "T2": T2UltimoValor, "T3": T3PorPunto}


def seleccionar_gemelas(X_ent, tau, candidatos=None, h_val=1, frac_val: float = 0.2,
                        pliegues: int = 1, pesos_tau=None,
                        pliegue=None) -> tuple[dict, pd.DataFrame]:
    """Ajusta las referencias y las gemelas T1-T3, con sus rezagos elegidos por validación.

    La validación hacia adelante (`validar_por_prediccion`) ocurre dentro de `X_ent`, igual que en
    los FAR; después cada gemela se reajusta con todo `X_ent`.

    Parámetros
    ----------
    X_ent : array-like (T, G)
        Curvas de entrenamiento en orden temporal.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    candidatos : dict o None, por defecto None
        {gemela: lista de rezagos}; reemplaza entradas de `CANDIDATOS`.
    h_val : int o tuple[int, ...], por defecto 1
        Horizonte de la validación; con varios se promedian los RMSE_F.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.

    Devuelve
    --------
    tuple[dict, pd.DataFrame]
        ({nombre: modelo ajustado}, tabla con gemela, rezagos, rmse_val y elegido). Nombres: media,
        persistencia, semanal, T1, T2, T3.

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - ValueError si alguna gemela no tiene ningún candidato ajustable.
    - Las claves de `candidatos` distintas de "T1", "T2" y "T3" se ignoran.
    """
    dom = como_dominio(tau, pesos_tau)
    X_ent = np.asarray(X_ent, dtype=float)
    cand = {**CANDIDATOS, **(candidatos or {})}
    modelos = {"media": Media(dom).ajustar(X_ent),
               "persistencia": Ingenuo(dom, 1).ajustar(X_ent),
               "semanal": Ingenuo(dom, 7).ajustar(X_ent)}
    filas = []
    for nombre, Clase in _CLASES.items():
        elegido, errores = validar_por_prediccion(
            X_ent, dom, lambda r, C=Clase: C(dom, list(r)), [tuple(r) for r in cand[nombre]],
            h_val, frac_val, pliegues, pliegue=pliegue)
        modelos[nombre] = Clase(dom, list(elegido)).ajustar(X_ent)
        filas += [{"gemela": nombre, "rezagos": str(list(r)), "rmse_val": e, "elegido": r == elegido}
                  for r, e in errores.items()]
    return modelos, pd.DataFrame(filas)
