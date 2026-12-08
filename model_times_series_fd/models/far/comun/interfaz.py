"""Contrato común de los estimadores FAR.

Lo que recibe cada constructor depende del método (p y criterio en Bosq, k y alpha en
Kargin-Onatski, k y suavidad en la CCA), pero todos:

* se construyen sobre la grilla `tau` (o un `Dominio`) con `pesos_tau` opcionales;
* reciben los datos en `ajustar(X)`, X (T, G) con una curva por fila, y devuelven el modelo;
* pronostican con `predecir(X, h=1, modo="iterado")`: X es un bloque contiguo (n, G) y la
  salida, (n - m + 1, G); la fila k pronostica la curva h pasos después de X[k + m - 1] con
  sólo X[:k + m] (m, el rezago máximo; con un rezago, una fila por curva). `modo` es
  "iterado" (Psi aplicado h veces) o "directo" (operador estimado a h pasos).

Sobre esas dos piezas `ModeloFAR` arma `residuos` e `intervalos`. Tras ajustar, cada método
expone la forma Psi = sum_j a_j (x) b_j: `pesos_` (b_j), `cargas_` (a_j), `criterio_` (de
mayor a menor), `d_`, `nucleo(rezago)`, `radio_espectral()` y `proporcion_explicada()`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ....utils.quadrature import como_dominio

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
    `predecir`, `nucleo`, `radio_espectral` y `proporcion_explicada`.
    """

    def __init__(self, tau, pesos_tau=None, rezagos=1):
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        if np.any(self.w <= 0):
            raise ValueError("Los pesos de cuadratura deben ser positivos.")
        self.rezagos_ = lista_rezagos(rezagos)
        self.m = max(self.rezagos_)                      # rezago maximo

    # ---------- contrato ----------
    @abstractmethod
    def ajustar(self, X) -> "ModeloFAR":
        """Estima todo con las curvas X (T, G) del entrenamiento y devuelve el modelo."""

    @abstractmethod
    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """(n - m + 1, G): pronostico a h pasos desde cada origen con historia completa."""

    @abstractmethod
    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """psi_i(tau, s) del rezago i en la grilla (G, G)."""

    @abstractmethod
    def radio_espectral(self) -> float:
        """Radio espectral de Psi (de la matriz compañera con varios rezagos); < 1 si es estable."""

    @abstractmethod
    def proporcion_explicada(self) -> float:
        """sum_{j<=k} criterio_j / sum_j criterio_j."""

    # ---------- sobre `predecir` ----------
    def residuos(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        """X_{origen+h} - pronostico, sobre una secuencia contigua X."""
        X = curvas(X, self.tau.size)
        n_obs = X.shape[0] - self.m + 1 - h
        if n_obs < 1:
            raise ValueError("Secuencia demasiado corta para este h y estos rezagos.")
        return X[self.m - 1 + h:] - self.predecir(X, h, modo)[:n_obs]

    def intervalos(self, X, h: int = 1, modo: str = "iterado", nivel: float = 0.95,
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
        E = self.residuos(self.X_ent_, h, modo) if residuos is None else curvas(residuos, self.tau.size)
        pred = self.predecir(X, h, modo)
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
