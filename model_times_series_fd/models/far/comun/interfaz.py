"""Contrato común de los estimadores FAR.

Lo que recibe cada constructor depende del método (rezagos y componentes en Bosq, k y alpha en
Kargin-Onatski, k y suavidad en la CCA), pero todos:

* se construyen sobre la grilla `tau` (o un `Dominio`) con `pesos_tau` opcionales;
* reciben los datos en `ajustar(X)`, X (T, G) con una curva por fila, y devuelven el modelo;
* pronostican con `predecir(X, h=1)`: X es un bloque contiguo (n, G) y la salida,
  (n - m + 1, G); la fila k pronostica la curva h pasos después de X[k + m - 1] con sólo
  X[:k + m] (m, el rezago máximo; con un rezago, una fila por curva). El pronóstico es
  iterado: con t se pronostica t+1, con ese pronóstico t+2, y así hasta t+h.

Sobre esas dos piezas `ModeloFAR` arma `residuos` e `intervalos`. Los tres métodos FAR (Bosq,
KO, CCA) exponen además, con el mismo nombre, tras ajustar:

    mu_, d_, rezagos_, X_ent_
    importancia_   todas las direcciones, de mayor a menor (lambda_j en Bosq, sigma_j^2 en KO,
                   r_j^2 en la CCA); `proporcion_explicada()` = sum_{j<=d} / sum_j
    pesos_, cargas_, direcciones_   la forma Psi = sum_j a_j (x) b_j (b_j, a_j, a_j / ||a_j||)
    seleccion_     `Seleccion` del truncamiento
    n_obs_         (T, ecuaciones efectivas)
    sigma_         covarianza de los residuos a un paso del entrenamiento, en las coordenadas
                   del método (scores en Bosq, z = (X - mu) sqrt(w) en KO y CCA)

y `nucleo(rezago)`, `radio_espectral()`, `resumen()`, `tabla_validacion()` y un `repr` de una
línea. Los tres aceptan variables exógenas escalares, `ajustar(X, exogenas=Z)`:

    X_t = mu + sum_k beta_k (z_{t,k} - z̄_k) + U_t,     U_t el FAR del método,

con beta_k(τ) por MCO en el entrenamiento y todo lo anterior referido a U_t. Al pronosticar,
`predecir(X, h, exogenas=Z)` lleva una fila por día de X más las de los h días siguientes, que
deben conocerse de antemano (p. ej. el calendario). Con criterio "fijo" o "varianza", `seleccion_` se calcula la primera vez que se pide.

Funciones
---------
- `lista_rezagos(rezagos)`: normaliza la especificación de rezagos a una lista.

Clases
------
- `ModeloFAR`: contrato común (clase abstracta) de los FAR, el SARIMA y la persistencia.
    - `ajustar(X)`: estima todo con las curvas del entrenamiento (abstracto).
    - `predecir(X, ...)`: pronostica, iterado a h pasos, desde cada origen con historia completa
      (abstracto).
    - `nucleo(...)`: devuelve el núcleo psi_i(τ, s) de un rezago en la grilla (abstracto).
    - `radio_espectral()`: calcula el radio espectral de Psi (abstracto).
    - `efecto_exogenas(exogenas)`: curva que suman las exógenas cada día.
    - `proporcion_explicada()`: calcula la parte de la importancia total que retiene el
      truncamiento.
    - `seleccion_`: cómo se eligió el truncamiento, como `Seleccion`.
    - `tabla_validacion()`: devuelve los errores de validación de los candidatos evaluados.
    - `resumen()`: resume lo esencial del modelo ajustado.
    - `residuos(X, ...)`: calcula los residuos de pronóstico a h pasos sobre una secuencia
      contigua.
    - `residuos_validacion(...)`: calcula los errores fuera de muestra dentro del entrenamiento.
    - `errores_calibracion(horizontes, ...)`: reúne los errores que calibran las bandas de varios h.
    - `intervalos(X, ...)`: devuelve el pronóstico y su banda, calibrada con errores de
      entrenamiento o de validación.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ....fit.bandas import limites_banda
from ....utils.curvas import curvas
from ....utils.quadrature import como_dominio
from .exogenas import matriz_exogenas
from .validacion import (bloques_de_validacion, horizontes_validacion, pronosticos_en_bloques,
                         seleccionar_por_validacion)

__all__ = ["ModeloFAR", "curvas", "lista_rezagos"]

CALIBRACIONES = ("entrenamiento", "validacion")


def lista_rezagos(rezagos) -> list[int]:
    """Normaliza la especificación de rezagos a una lista.

    Parámetros
    ----------
    rezagos : int o iterable de int
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.

    Devuelve
    --------
    list[int]
        Entero p -> [1, ..., p]; lista -> ordenada y sin repetidos.

    Restricciones
    -------------
    - Rezagos enteros >= 1 y al menos uno (ValueError).
    """
    if isinstance(rezagos, (int, np.integer)):
        L = list(range(1, int(rezagos) + 1))
    else:
        L = sorted({int(i) for i in rezagos})
    if not L or L[0] < 1:
        raise ValueError("rezagos debe ser un entero >= 1 o una lista de enteros >= 1.")
    return L


class ModeloFAR(ABC):
    """Contrato común de los estimadores FAR: grilla, rezagos, residuos e intervalos.

    Clase abstracta. Las subclases llaman a `super().__init__(tau, pesos_tau, rezagos)` y definen
    `ajustar`, `predecir`, `nucleo` y `radio_espectral`; los métodos FAR, además, `metodo`,
    `_clon()` (copia sin ajustar), `_candidato()` y `_estimador()` para `seleccion_` y `resumen()`.

    Modelo
    ------
    Autorregresivo funcional, FAR(p):
        X_t - mu = sum_{i en rezagos} Psi_i (X_{t-i} - mu) + eps_t,
    con Psi_i un operador integral de núcleo psi_i(τ, s).

    Supuestos
    ---------
    - El proceso es estacionario y de segundo orden (E||X_t||² finito); en la práctica, radio
      espectral < 1.
    - Los errores eps_t son curvas de media cero, no correlacionadas entre sí ni con el pasado.
    - Todas las curvas están observadas sin faltantes en la misma grilla, a intervalos regulares de
      tiempo.

    Parámetros del modelo
    ---------------------
    - mu, la curva media; Psi_i, un operador por rezago; el truncamiento (d o k), que regulariza la
      inversa no acotada de la covarianza.

    Ajuste
    ------
    `ajustar(X)` estima todo con las curvas de entrenamiento; el cómo lo define cada subclase. El
    pronóstico a h pasos es iterado.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.

    Atributos
    ---------
    dominio, tau, w : Dominio, np.ndarray (G,), np.ndarray (G,)
        Grilla y pesos de cuadratura.
    rezagos_, m : list[int], int
        Rezagos del modelo y el mayor de ellos.
    metodo : str o None
        Nombre corto del método: "bosq", "ko" o "cca".
    X_ent_, mu_, d_, importancia_, sigma_, n_obs_ : según el método
        Lo que deja `ajustar` (ver el módulo).
    coef_exogenas_, nombres_exogenas_, exo_ent_ : np.ndarray (q, G), list o None, np.ndarray (T, q)
        Curvas beta_k, nombres de las variables y exógenas de entrenamiento; None sin exógenas.

    Restricciones
    -------------
    - Los pesos de cuadratura deben ser estrictamente positivos (ValueError): `pesos_tau` no admite
      ceros.
    - Rezagos enteros >= 1.
    """

    metodo: str | None = None                            # "bosq", "ko", "cca"
    _parametros: tuple = ("d",)                          # coordenadas de un candidato
    exo_ent_ = coef_exogenas_ = nombres_exogenas_ = None # sin exógenas

    def __init__(self, tau, pesos_tau=None, rezagos=1):
        """Guarda la grilla y los rezagos, y deja la validación por defecto.

        La validación por defecto es la última fracción 0.2 del entrenamiento, un bloque y h = 1.

        Parámetros
        ----------
        Los de la clase (ver `ModeloFAR`).

        Restricciones
        -------------
        - ValueError si algún peso no es positivo o los rezagos no son válidos.
        """
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.rezagos_ = lista_rezagos(rezagos)
        self.m = max(self.rezagos_)                      # rezago maximo
        self._criterio = "fijo"
        self._validacion = dict(frac_val=0.2, pliegues=1, h_val=1)
        self._pliegue = None                             # corrección por pliegue de la validación
        self._seleccion = None

    # ---------- contrato ----------
    @abstractmethod
    def ajustar(self, X) -> "ModeloFAR":
        """Estima todo con las curvas del entrenamiento.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.

        Devuelve
        --------
        ModeloFAR
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - X debe tener G columnas y ningún NaN ni infinito (ValueError).
        """

    @abstractmethod
    def predecir(self, X, h: int = 1) -> np.ndarray:
        """Pronóstico iterado a h pasos desde cada origen con historia completa.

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
        - `h` >= 1 (ValueError).
        - Se necesitan al menos m curvas de historia (ValueError).
        - La fila k usa sólo X[:k + m]; el bloque no puede tener días faltantes.
        """

    @abstractmethod
    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """Núcleo psi_i(τ, s) del rezago i en la grilla.

        Parámetros
        ----------
        rezago : int o None, por defecto None
            Rezago del núcleo; None usa el primero de `rezagos_`.

        Devuelve
        --------
        np.ndarray (G, G)
            Fila τ (curva pronosticada), columna s (curva de origen).

        Restricciones
        -------------
        - El modelo debe estar ajustado y `rezago` estar en `rezagos_`.
        """

    @abstractmethod
    def radio_espectral(self) -> float:
        """Radio espectral de Psi (de la matriz compañera con varios rezagos).

        Devuelve
        --------
        float
            Mayor módulo de los autovalores; < 1 si el modelo es estable.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """

    # ---------- exogenas ----------
    def _regresion(self, X, exogenas, filtro=None) -> np.ndarray:
        """Estima beta_k(τ) por MCO y devuelve las curvas sin el efecto de las exógenas.

        Parámetros
        ----------
        X : np.ndarray (T, G)
            Curvas de entrenamiento.
        exogenas : pd.DataFrame, array-like (T, q) o None
            Exógenas de los mismos días; None deja el modelo sin ellas.
        filtro : callable o None, por defecto None
            Diferencia que se aplica a X y a las exógenas antes de la regresión (SARIMA).

        Devuelve
        --------
        np.ndarray (T, G)
            U = X - efecto; con la misma media que X.

        Restricciones
        -------------
        - Una fila de exógenas por curva (ValueError).
        - Con columnas constantes o colineales usa la solución de norma mínima, sin aviso.
        """
        if exogenas is None:
            self.exo_ent_ = self.coef_exogenas_ = self.nombres_exogenas_ = None
            return X
        Z, self.nombres_exogenas_ = matriz_exogenas(exogenas, X.shape[0])
        self.exo_ent_, self._media_exo = Z, Z.mean(axis=0)
        D, Y = Z - self._media_exo, X - X.mean(axis=0)
        if filtro is not None:
            D, Y = filtro(D), filtro(Y)
            D[np.abs(D) < 1e-10 * max(np.abs(Z).max(), 1e-300)] = 0.0   # redondeo de la diferencia
        self.coef_exogenas_ = np.linalg.lstsq(D, Y, rcond=1e-10)[0]
        return X - self.efecto_exogenas(Z)

    def efecto_exogenas(self, exogenas) -> np.ndarray:
        """Curva que suman las exógenas cada día, respecto de la media de entrenamiento.

        Parámetros
        ----------
        exogenas : pd.DataFrame o array-like (n, q)
            Exógenas, con las columnas del ajuste.

        Devuelve
        --------
        np.ndarray (n, G)
            sum_k beta_k(τ) (z_{t,k} - z̄_k).

        Restricciones
        -------------
        - El modelo debe haberse ajustado con exógenas (RuntimeError).
        - Las mismas columnas, en el mismo orden (ValueError).
        """
        if self.coef_exogenas_ is None:
            raise RuntimeError("El modelo no se ajustó con exógenas.")
        Z, nombres = matriz_exogenas(exogenas)
        if Z.shape[1] != self.coef_exogenas_.shape[0] or (
                None not in (nombres, self.nombres_exogenas_) and nombres != self.nombres_exogenas_):
            raise ValueError("Las exógenas deben tener las mismas columnas que en el ajuste.")
        return (Z - self._media_exo) @ self.coef_exogenas_

    def _separar_exogenas(self, X, h: int, exogenas):
        """Quita a X el efecto de las exógenas y devuelve el de los días pronosticados.

        Parámetros
        ----------
        X : np.ndarray (n, G)
            Bloque de curvas.
        h : int
            Horizonte.
        exogenas : pd.DataFrame, array-like (n + h, q) o None
            Exógenas de los días de X y de los h siguientes.

        Devuelve
        --------
        tuple[np.ndarray, np.ndarray o float]
            (U (n, G), efecto (n - m + 1, G) de los días objetivo); (X, 0.0) sin exógenas.

        Restricciones
        -------------
        - Se piden si y sólo si el modelo se ajustó con ellas, con n + h filas (ValueError).
        """
        if (exogenas is None) != (self.coef_exogenas_ is None):
            raise ValueError("Pasar `exogenas` al predecir si, y sólo si, se ajustó con ellas.")
        if exogenas is None:
            return X, 0.0
        n = X.shape[0]
        if len(exogenas) != n + h:
            raise ValueError(f"Al predecir, las exógenas deben tener {n + h} filas (n + h); "
                             f"recibidas {len(exogenas)}.")
        efecto = self.efecto_exogenas(exogenas)
        return X - efecto[:n], efecto[self.m - 1 + h:]

    def proporcion_explicada(self) -> float:
        """Parte de la importancia total que retiene el truncamiento.

        Devuelve
        --------
        float
            sum_{j<=d} importancia_j / sum_j importancia_j, en (0, 1].

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - No es comparable entre métodos: la importancia mide algo distinto en cada uno.
        """
        imp = self.importancia_
        return float(imp[:self.d_].sum() / imp.sum())

    # ---------- seleccion y resumen ----------
    @property
    def seleccion_(self):
        """Cómo se eligió el truncamiento.

        Con criterio "fijo" o "varianza" es la regla evaluada en la validación hacia adelante del
        entrenamiento; se calcula la primera vez que se pide.

        Devuelve
        --------
        Seleccion o None
            La elección y sus errores de validación; None si el modelo no está ajustado.

        Restricciones
        -------------
        - Usa sólo `X_ent_`. La primera consulta puede ser lenta, porque reajusta el modelo por
          bloque.
        """
        if self._seleccion is None and getattr(self, "X_ent_", None) is not None:
            v = self._validacion
            _, self._seleccion = seleccionar_por_validacion(
                self.X_ent_, self.dominio, lambda _: self._clon(), [self._candidato()],
                self._criterio, self._parametros, v["frac_val"], v["pliegues"], v["h_val"],
                getattr(self, "_pliegue", None), self.exo_ent_)
        return self._seleccion

    @seleccion_.setter
    def seleccion_(self, valor) -> None:
        """Fija la `Seleccion` del modelo.

        Parámetros
        ----------
        valor : Seleccion o None
            Elección a guardar; None obliga a recalcularla.

        Devuelve
        --------
        None
            Sólo asigna.

        Restricciones
        -------------
        - No comprueba que corresponda al modelo ajustado.
        """
        self._seleccion = valor

    def _clon(self) -> "ModeloFAR":
        """Copia sin ajustar con la misma configuración (la regla, no el d resuelto).

        Devuelve
        --------
        ModeloFAR
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - NotImplementedError si la subclase no lo define.
        """
        raise NotImplementedError(f"{type(self).__name__} no define _clon.")

    def _replica(self) -> "ModeloFAR":
        """Copia sin ajustar con el truncamiento ya resuelto, para `residuos_validacion`.

        Devuelve
        --------
        ModeloFAR
            Modelo nuevo, listo para `ajustar`; por defecto, el de `_clon`.

        Restricciones
        -------------
        - Las subclases cuyo `_clon` vuelve a elegir el truncamiento deben redefinirlo.
        """
        return self._clon()

    def _candidato(self):
        """Clave del modelo en `Seleccion.errores`.

        Devuelve
        --------
        int o tuple
            El truncamiento, o la tupla de hiperparámetros en KO y CCA.

        Restricciones
        -------------
        - El modelo debe estar ajustado si la clave es `d_`.
        """
        return self.d_

    def _estimador(self) -> str:
        """Nombre del estimador del operador, para `resumen`.

        Devuelve
        --------
        str
            Vacío en la clase base; lo define cada método.

        Restricciones
        -------------
        - Sólo descriptivo.
        """
        return ""

    def _resumen_propio(self) -> dict:
        """Entradas de `resumen` propias del método.

        Devuelve
        --------
        dict
            {nombre: valor}; vacío en la clase base.

        Restricciones
        -------------
        - Los nombres no deben repetir los comunes, porque los reemplazarían.
        """
        return {}

    def tabla_validacion(self) -> pd.DataFrame:
        """Errores de validación de los candidatos evaluados.

        Devuelve
        --------
        pd.DataFrame
            Una fila por candidato: sus parámetros y rmse_val.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self.seleccion_.tabla()

    def resumen(self) -> pd.Series:
        """Lo esencial del modelo ajustado, igual en los tres métodos más lo propio de cada uno.

        Devuelve
        --------
        pd.Series
            metodo, rezagos, estimador, criterio, d, rmse_val, proporcion_explicada,
            radio_espectral, n_obs, n_ecuaciones y lo de `_resumen_propio`.

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - Con criterio "fijo" o "varianza" dispara el cálculo de `seleccion_`.
        """
        if getattr(self, "X_ent_", None) is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el resumen.")
        s = self.seleccion_
        return pd.Series({
            "metodo": self.metodo, "rezagos": list(self.rezagos_), "estimador": self._estimador(),
            "criterio": s.criterio, "d": int(self.d_), "rmse_val": s.rmse_val,
            "proporcion_explicada": self.proporcion_explicada(),
            "radio_espectral": self.radio_espectral(),
            "n_obs": int(self.n_obs_[0]), "n_ecuaciones": int(self.n_obs_[1]),
            **self._resumen_propio()})

    def __repr__(self) -> str:
        """Descripción del modelo en una línea.

        Devuelve
        --------
        str
            Clase y rezagos; si está ajustado, también d, su criterio y el radio espectral.

        Restricciones
        -------------
        - No dispara la validación de `seleccion_`.
        """
        nombre = type(self).__name__
        if getattr(self, "X_ent_", None) is None:
            return f"{nombre}(rezagos={self.rezagos_}, sin ajustar)"
        if getattr(self, "d_", None) is None:
            return f"{nombre}(rezagos={self.rezagos_})"
        criterio = self._seleccion.criterio if self._seleccion is not None else self._criterio
        return (f"{nombre}(rezagos={self.rezagos_}, d={self.d_} por {criterio}, "
                f"ρ={self.radio_espectral():.2f})")

    @staticmethod
    def _covarianza(E) -> np.ndarray:
        """Covarianza de los residuos, sin centrar.

        Parámetros
        ----------
        E : np.ndarray (n, dim)
            Residuos en las coordenadas del método.

        Devuelve
        --------
        np.ndarray (dim, dim)
            E'E / n.

        Restricciones
        -------------
        - Supone residuos de media aproximadamente cero; n >= 1.
        """
        return E.T @ E / E.shape[0]

    # ---------- sobre `predecir` ----------
    def residuos(self, X, h: int = 1, exogenas=None) -> np.ndarray:
        """Residuos de pronóstico a h pasos sobre una secuencia contigua.

        Parámetros
        ----------
        X : array-like (n, G)
            Curvas contiguas en orden temporal.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).
        exogenas : pd.DataFrame o array-like (n, q) o None, por defecto None
            Exógenas de los días de X; obligatorias si se ajustó con ellas.

        Devuelve
        --------
        np.ndarray (n - m + 1 - h, G)
            X_{origen+h} menos su pronóstico, un origen por fila.

        Restricciones
        -------------
        - n >= m + h (ValueError).
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        - Sobre el entrenamiento son residuos en muestra: subestiman el error fuera de ella.
        """
        X = curvas(X, self.tau.size)
        n_obs = X.shape[0] - self.m + 1 - h
        if n_obs < 1:
            raise ValueError("Secuencia demasiado corta para este h y estos rezagos.")
        if exogenas is not None:                         # n - h orígenes y sus h días siguientes
            return X[self.m - 1 + h:] - self.predecir(X[:-h], h, exogenas=exogenas)
        return X[self.m - 1 + h:] - self.predecir(X, h)[:n_obs]

    def residuos_validacion(self, h=1, frac_val: float = 0.5, pliegues: int = 5, pliegue=None):
        """Errores de pronóstico fuera de muestra, dentro del entrenamiento.

        Reajusta el modelo, con su truncamiento ya elegido, antes de cada bloque del tramo final de
        `X_ent_` y pronostica el bloque. A diferencia de `residuos(X_ent_)`, incluye el error de
        estimación; son los que calibran las bandas con `calibracion="validacion"`.

        Parámetros
        ----------
        h : int o iterable de int, por defecto 1
            Horizonte; con varios se hace un solo ajuste por bloque.
        frac_val : float, por defecto 0.5
            Fracción final del entrenamiento que se pronostica, en (0, 1).
        pliegues : int, por defecto 5
            Bloques consecutivos, con ventana expansiva; un ajuste por bloque.
        pliegue : callable o None, por defecto None
            `pliegue(a)` (n, G) se suma a X en el bloque que empieza en a (p. ej.
            `CorreccionSemanal`); None usa el que recibió el modelo, si lo tiene.

        Devuelve
        --------
        np.ndarray (n_val, G) o dict[int, np.ndarray]
            Observado menos pronóstico, una fila por día; con varios h, {h: errores}.

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - Usa sólo `X_ent_`: no hay look-ahead sobre la prueba. Los hiperparámetros sí se eligieron
          con parte de esos días.
        - Cada bloque se ajusta con menos curvas que el modelo final, así que los errores tienden a
          ser algo mayores que los de la prueba.
        - ValueError si el modelo no se puede ajustar en el primer bloque.
        """
        if getattr(self, "X_ent_", None) is None:
            raise RuntimeError("Ajustar el modelo antes de pedir errores de validación.")
        hs = horizontes_validacion(h)
        bloques = bloques_de_validacion(self.X_ent_.shape[0], frac_val, pliegues)
        r = pronosticos_en_bloques(self.X_ent_, self._replica, bloques, hs,
                                   self._pliegue if pliegue is None else pliegue, self.exo_ent_)
        E = {k: o - p for k, (o, p) in r.items()}
        return E[hs[0]] if np.isscalar(h) else E

    def errores_calibracion(self, horizontes, calibracion: str = "entrenamiento",
                            **opciones) -> dict:
        """Errores para calibrar las bandas de varios horizontes, en un solo cálculo.

        Parámetros
        ----------
        horizontes : iterable de int
            Horizontes.
        calibracion : {"entrenamiento", "validacion"}, por defecto 'entrenamiento'
            "entrenamiento": `residuos(X_ent_, h)`; "validacion": `residuos_validacion`.
        **opciones
            Opciones de `residuos_validacion` (frac_val, pliegues, pliegue).

        Devuelve
        --------
        dict[int, np.ndarray]
            {h: errores (n_e, G)}, para pasar como `residuos` a `intervalos`.

        Restricciones
        -------------
        - `calibracion` válida (ValueError); las opciones se ignoran con "entrenamiento".
        """
        if calibracion not in CALIBRACIONES:
            raise ValueError(f"calibracion debe ser una de {CALIBRACIONES}; recibido {calibracion!r}.")
        hs = horizontes_validacion(horizontes)
        if calibracion == "validacion":
            return self.residuos_validacion(hs, **opciones)
        exo = {} if self.exo_ent_ is None else {"exogenas": self.exo_ent_}
        return {h: self.residuos(self.X_ent_, h, **exo) for h in hs}

    def intervalos(self, X, h: int = 1, nivel: float = 0.95,
                   tipo: str = "puntual", residuos=None, calibracion: str = "entrenamiento",
                   exogenas=None):
        """Pronóstico y banda, sumándole cuantiles de los errores del modelo.

        tipo="puntual": cuantiles por τ (cobertura por punto). tipo="simultaneo": pred + m(τ) ± c
        s(τ), con c el cuantil `nivel` de max_τ |e - m| / s sobre las curvas residuales (cobertura
        de la curva entera).

        Parámetros
        ----------
        X : array-like (n, G)
            Bloque contiguo de curvas en orden temporal, con n >= m.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).
        nivel : float, por defecto 0.95
            Cobertura nominal, en (0, 1).
        tipo : {"puntual", "simultaneo"}, por defecto 'puntual'
            Tipo de banda.
        residuos : array-like (n_e, G) o None, por defecto None
            Errores ya calculados a horizonte h; None los calcula según `calibracion`.
        calibracion : {"entrenamiento", "validacion"}, por defecto 'entrenamiento'
            De dónde salen los errores. "entrenamiento": residuos en muestra, que subestiman el
            error y dejan la banda corta si el modelo es grande. "validacion": errores fuera de
            muestra de `residuos_validacion`. Con `residuos`, sólo dice de qué clase son.
        exogenas : pd.DataFrame o array-like (n + h, q) o None, por defecto None
            Exógenas de los días de X y de los h siguientes; obligatorias si se ajustó con ellas.

        Devuelve
        --------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            (pred, li, ls), cada uno (n - m + 1, G).

        Restricciones
        -------------
        - `nivel` en (0, 1) y `tipo` válido (ValueError); el modelo debe estar ajustado.
        - Supone errores de distribución estable en el tiempo: el ancho no depende del origen.
        - La precisión de los cuantiles depende del número de residuos.
        """
        if calibracion not in CALIBRACIONES:
            raise ValueError(f"calibracion debe ser una de {CALIBRACIONES}; recibido {calibracion!r}.")
        E = (self.errores_calibracion((h,), calibracion)[h] if residuos is None
             else curvas(residuos, self.tau.size, "residuos"))
        lo, hi = limites_banda(E, nivel, tipo, fuera_de_muestra=calibracion == "validacion")
        pred = self.predecir(X, h) if exogenas is None else self.predecir(X, h, exogenas=exogenas)
        return pred, pred + lo, pred + hi

    def _estado(self, xi) -> np.ndarray:
        """Apila la historia de cada origen, con lo más reciente primero.

        Parámetros
        ----------
        xi : np.ndarray (n, d)
            Coordenadas de las curvas en orden temporal.

        Devuelve
        --------
        np.ndarray (n - m + 1, m, d)
            S[k, j] = coordenadas del origen k menos j; los orígenes parten en m - 1.

        Restricciones
        -------------
        - Se necesitan al menos m curvas de historia (ValueError).
        """
        n, m = xi.shape[0], self.m
        if n < m:
            raise ValueError(f"Se necesitan al menos {m} curvas de historia; recibidas {n}.")
        return np.stack([xi[m - 1 - j:n - j] for j in range(m)], axis=1)
