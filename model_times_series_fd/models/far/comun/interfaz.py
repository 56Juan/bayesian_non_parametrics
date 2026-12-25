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
línea. Con criterio "fijo" o "varianza", `seleccion_` se calcula la primera vez que se pide.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ....utils.quadrature import como_dominio
from .validacion import seleccionar_por_validacion

__all__ = ["ModeloFAR", "curvas", "lista_rezagos"]


def curvas(X, G: int) -> np.ndarray:
    """X como matriz (n, G) de floats; una curva suelta (G,) pasa a (1, G)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != G:
        raise ValueError(f"X debe ser (n, {G}); recibido {X.shape}.")
    return X


def lista_rezagos(rezagos) -> list[int]:
    """Entero p -> [1, ..., p]; lista -> ordenada y sin repetidos."""
    if isinstance(rezagos, (int, np.integer)):
        L = list(range(1, int(rezagos) + 1))
    else:
        L = sorted({int(i) for i in rezagos})
    if not L or L[0] < 1:
        raise ValueError("rezagos debe ser un entero >= 1 o una lista de enteros >= 1.")
    return L


class ModeloFAR(ABC):
    """Base de los estimadores FAR: grilla, rezagos, residuos e intervalos.

    Las subclases llaman a `super().__init__(tau, pesos_tau, rezagos)` y definen `ajustar`,
    `predecir`, `nucleo` y `radio_espectral`; los métodos FAR, además, `metodo`, `_clon()`
    (copia sin ajustar), `_candidato()` y `_estimador()` para `seleccion_` y `resumen()`.
    """

    metodo: str | None = None                            # "bosq", "ko", "cca"
    _parametros: tuple = ("d",)                          # coordenadas de un candidato

    def __init__(self, tau, pesos_tau=None, rezagos=1):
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
        """Estima todo con las curvas X (T, G) del entrenamiento y devuelve el modelo."""

    @abstractmethod
    def predecir(self, X, h: int = 1) -> np.ndarray:
        """(n - m + 1, G): pronostico iterado a h pasos desde cada origen con historia completa."""

    @abstractmethod
    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi_i(tau, s) del rezago i en la grilla (G, G)."""

    @abstractmethod
    def radio_espectral(self) -> float:
        """Radio espectral de Psi (de la matriz compañera con varios rezagos); < 1 si es estable."""

    def proporcion_explicada(self) -> float:
        """sum_{j<=d} importancia_j / sum_j importancia_j."""
        imp = self.importancia_
        return float(imp[:self.d_].sum() / imp.sum())

    # ---------- seleccion y resumen ----------
    @property
    def seleccion_(self):
        """`Seleccion` del truncamiento; con "fijo" o "varianza", la regla evaluada en la
        validación hacia adelante del entrenamiento (se calcula al pedirla)."""
        if self._seleccion is None and getattr(self, "X_ent_", None) is not None:
            v = self._validacion
            _, self._seleccion = seleccionar_por_validacion(
                self.X_ent_, self.dominio, lambda _: self._clon(), [self._candidato()],
                self._criterio, self._parametros, v["frac_val"], v["pliegues"], v["h_val"],
                getattr(self, "_pliegue", None))
        return self._seleccion

    @seleccion_.setter
    def seleccion_(self, valor) -> None:
        self._seleccion = valor

    def _clon(self) -> "ModeloFAR":
        """Copia sin ajustar con la misma configuración (la regla, no el d resuelto)."""
        raise NotImplementedError(f"{type(self).__name__} no define _clon.")

    def _candidato(self):
        """Clave del modelo en `Seleccion.errores`."""
        return self.d_

    def _estimador(self) -> str:
        return ""

    def _resumen_propio(self) -> dict:
        return {}

    def tabla_validacion(self) -> pd.DataFrame:
        """(parámetros del candidato, rmse_val), una fila por candidato evaluado."""
        return self.seleccion_.tabla()

    def resumen(self) -> pd.Series:
        """Lo esencial del modelo ajustado, igual en los tres métodos más lo propio de cada uno."""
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
        """E' E / n de los residuos (n, dim), sin centrar."""
        return E.T @ E / E.shape[0]

    # ---------- sobre `predecir` ----------
    def residuos(self, X, h: int = 1) -> np.ndarray:
        """X_{origen+h} - pronostico, sobre una secuencia contigua X."""
        X = curvas(X, self.tau.size)
        n_obs = X.shape[0] - self.m + 1 - h
        if n_obs < 1:
            raise ValueError("Secuencia demasiado corta para este h y estos rezagos.")
        return X[self.m - 1 + h:] - self.predecir(X, h)[:n_obs]

    def intervalos(self, X, h: int = 1, nivel: float = 0.95,
                   tipo: str = "puntual", residuos=None):
        """(pred, li, ls) sumando al pronostico cuantiles de los residuos de entrenamiento.

        tipo="puntual": cuantiles por tau (cobertura por punto).
        tipo="simultaneo": pred + m(tau) +- c s(tau), con c el cuantil `nivel` de
        max_tau |e - m| / s sobre las curvas residuales (cobertura de la curva entera).
        `residuos` (n, G) permite calibrar con otros residuos; por defecto, los del
        entrenamiento a horizonte h, que subestiman el error fuera de muestra.
        """
        if not 0 < nivel < 1:
            raise ValueError("nivel debe estar en (0, 1).")
        E = self.residuos(self.X_ent_, h) if residuos is None else curvas(residuos, self.tau.size)
        pred = self.predecir(X, h)
        a = 1.0 - nivel
        if tipo == "puntual":
            lo, hi = np.quantile(E, [a / 2, 1 - a / 2], axis=0)
        elif tipo == "simultaneo":
            mu_e = E.mean(axis=0)
            s = np.maximum(E.std(axis=0, ddof=1), 1e-12)
            c = np.quantile(np.max(np.abs(E - mu_e) / s, axis=1), nivel)
            lo, hi = mu_e - c * s, mu_e + c * s
        else:
            raise ValueError("tipo debe ser 'puntual' o 'simultaneo'.")
        return pred, pred + lo, pred + hi

    def _estado(self, xi) -> np.ndarray:
        """(n_orig, m, d): S[k, j] = coordenadas del origen k menos j; origenes desde m-1."""
        n, m = xi.shape[0], self.m
        if n < m:
            raise ValueError(f"Se necesitan al menos {m} curvas de historia; recibidas {n}.")
        return np.stack([xi[m - 1 - j:n - j] for j in range(m)], axis=1)
