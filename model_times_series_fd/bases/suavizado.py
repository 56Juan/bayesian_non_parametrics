"""Suavizado por minimos cuadrados en una base, con la metrica L2 de la cuadratura.

Cada curva se ajusta por separado: c = argmin ||x - Phi c||^2_w, con w los pesos de
`utils.quadrature`. Como cada dia se suaviza solo con sus propios puntos, no hay
look-ahead entre dias; lo unico que se elige con datos es K, y eso va con
entrenamiento (`elegir_K`).

Funciones
---------
- `elegir_K(X_ent, fabrica, candidatos, ...)`: elige el K que minimiza el GCV sobre las curvas de
  entrenamiento.

Clases
------
- `Suavizador`: base de funciones evaluada en la grilla y su ajuste por mínimos cuadrados.
    - `K`: número de funciones de la base.
    - `coeficientes(X)`: calcula los coeficientes de cada curva, por mínimos cuadrados ponderados.
    - `evaluar(C)`: reconstruye las curvas en la grilla a partir de sus coeficientes.
    - `suavizar(X)`: proyecta las curvas sobre la base: coeficientes y reconstrucción en un paso.
    - `gcv(X, ...)`: calcula la validación cruzada generalizada promedio de las curvas.
    - `error_l2(X)`: calcula el error L2 de reconstrucción, agregado sobre las curvas.
"""

from __future__ import annotations

import numpy as np

from ..utils.quadrature import como_dominio

__all__ = ["Suavizador", "elegir_K"]


class Suavizador:
    """Base de funciones evaluada en la grilla y su ajuste por mínimos cuadrados.

    Clase común de `BaseBSpline`, `BaseFourier`, `BaseSplinet`, `BaseWavelet` y `BaseTramos`: cada
    subclase arma Phi y hereda el ajuste, la evaluación y el GCV.

    Modelo
    ------
    Cada curva se representa como x(τ) ≈ Σ_k c_k φ_k(τ), con c = argmin ||x - Phi c||²_w y w los
    pesos de cuadratura.

    Supuestos
    ---------
    - Todas las curvas comparten la grilla y la base.
    - Cada curva se ajusta sólo con sus propios puntos: no hay look-ahead entre días.

    Parámetros del modelo
    ---------------------
    - K, el número de funciones de la base; es lo único que se elige con datos (`elegir_K`).

    Ajuste
    ------
    La matriz de proyección se calcula una vez al construir; ajustar una curva es un producto
    matricial, sin entrenamiento previo.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    Phi : array-like (G, K)
        Funciones de la base evaluadas en la grilla, una por columna.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    Phi : np.ndarray (G, K)
        Base evaluada.
    gram_ : np.ndarray (K, K)
        Productos internos <φ_j, φ_k> con los pesos w.
    dominio, tau, w : Dominio, np.ndarray (G,), np.ndarray (G,)
        Grilla y pesos de cuadratura.
    nombre : str
        Nombre corto de la base.

    Restricciones
    -------------
    - Phi debe ser (G, K) con K <= G (ValueError).
    - Las columnas deben ser linealmente independientes en la grilla; si no, LinAlgError.
    - Si la base no es ortonormal, la métrica L2 de los coeficientes lleva la matriz de Gram.
    """

    nombre = "base"

    def __init__(self, tau, Phi, pesos_tau=None):
        """Valida la base y calcula su Gram y la matriz de proyección.

        Parámetros
        ----------
        Los de la clase (ver `Suavizador`).

        Restricciones
        -------------
        - ValueError si Phi no es (G, K) o si K > G; LinAlgError si la Gram es singular.
        """
        self.dominio = como_dominio(tau, pesos_tau)
        self.tau, self.w = self.dominio.tau, self.dominio.w
        Phi = np.asarray(Phi, dtype=float)
        if Phi.ndim != 2 or Phi.shape[0] != self.tau.size:
            raise ValueError(f"Phi debe ser ({self.tau.size}, K); recibido {Phi.shape}.")
        if Phi.shape[1] > self.tau.size:
            raise ValueError("K no puede superar el numero de puntos de la grilla.")
        self.Phi = Phi
        self.gram_ = Phi.T @ (Phi * self.w[:, None])          # <phi_j, phi_k>
        self._proy = np.linalg.solve(self.gram_, Phi.T * self.w)  # (K, G)

    @property
    def K(self) -> int:
        """Número de funciones de la base.

        Devuelve
        --------
        int
            Columnas de Phi.

        Restricciones
        -------------
        - Sólo lectura; 1 <= K <= G.
        """
        return self.Phi.shape[1]

    def coeficientes(self, X) -> np.ndarray:
        """Coeficientes de cada curva en la base, por mínimos cuadrados ponderados.

        Parámetros
        ----------
        X : array-like (n, G) o (G,)
            Curvas en la grilla de la base.

        Devuelve
        --------
        np.ndarray (n, K)
            Una fila de coeficientes por curva.

        Restricciones
        -------------
        - Las curvas no pueden tener NaN: un faltante vuelve NaN toda la fila.
        - La última dimensión debe ser G.
        """
        return np.atleast_2d(np.asarray(X, dtype=float)) @ self._proy.T

    def evaluar(self, C) -> np.ndarray:
        """Reconstruye las curvas en la grilla a partir de sus coeficientes.

        Parámetros
        ----------
        C : array-like (n, K) o (K,)
            Coeficientes, una fila por curva.

        Devuelve
        --------
        np.ndarray (n, G)
            Curvas C Phi'.

        Restricciones
        -------------
        - La última dimensión debe ser K.
        """
        return np.atleast_2d(C) @ self.Phi.T

    def suavizar(self, X) -> np.ndarray:
        """Proyecta las curvas sobre la base: coeficientes y reconstrucción en un paso.

        Parámetros
        ----------
        X : array-like (n, G) o (G,)
            Curvas en la grilla de la base.

        Devuelve
        --------
        np.ndarray (n, G)
            Curvas representadas.

        Restricciones
        -------------
        - Las de `coeficientes`: sin NaN y con G puntos por curva.
        """
        return self.evaluar(self.coeficientes(X))

    def gcv(self, X, penalizacion: float = 1.0) -> float:
        """Validación cruzada generalizada promedio de las curvas.

        Es ||x - Hx||²_w / (1 - γK/G)², promediada sobre las curvas, con γ = `penalizacion`;
        `elegir_K` la minimiza.

        Parámetros
        ----------
        X : array-like (n, G) o (G,)
            Curvas con que se evalúa la base.
        penalizacion : float, por defecto 1.0
            γ, el castigo a cada función: 1 es el GCV usual, menor que 1 castiga menos y 0 deja sólo
            el error.

        Devuelve
        --------
        float
            GCV promedio; infinito si K = G (la base interpola) o si γK >= G.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - Curvas sin NaN y con G puntos.
        - `penalizacion` >= 0 (ValueError).
        """
        if not penalizacion >= 0:
            raise ValueError("penalizacion debe ser >= 0.")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        G = self.tau.size
        if max(1.0, penalizacion) * self.K >= G:
            return float("inf")
        R = X - self.suavizar(X)
        return float(np.mean(R**2 @ self.w) / (1 - penalizacion * self.K / G) ** 2)

    def error_l2(self, X) -> float:
        """Error L2 de reconstrucción, agregado sobre las curvas.

        Parámetros
        ----------
        X : array-like (n, G) o (G,)
            Curvas a reconstruir.

        Devuelve
        --------
        float
            Raíz del promedio de ||x - x̂||²_w.

        Restricciones
        -------------
        - Curvas sin NaN y con G puntos.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return float(np.sqrt(np.mean((X - self.suavizar(X)) ** 2 @ self.w)))


def elegir_K(X_ent, fabrica, candidatos, penalizacion: float = 1.0) -> tuple[int, dict]:
    """K que minimiza el GCV sobre las curvas de entrenamiento.

    Parámetros
    ----------
    X_ent : array-like (n, G)
        Curvas de entrenamiento.
    fabrica : callable
        `fabrica(K)` devuelve un `Suavizador` con K funciones.
    candidatos : iterable de int
        Valores de K a probar; los inválidos para la base se saltan.
    penalizacion : float, por defecto 1.0
        Castigo del GCV a cada función: 1 es el GCV usual; menor que 1 deja entrar más funciones.

    Devuelve
    --------
    tuple[int, dict]
        (K elegido, {K: GCV} de los candidatos válidos). En un empate gana el primero.

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - ValueError si ningún candidato es válido o si `penalizacion` < 0. Sólo se saltan los que dan
      ValueError.
    """
    if not penalizacion >= 0:
        raise ValueError("penalizacion debe ser >= 0.")
    tabla = {}
    for K in candidatos:
        try:
            tabla[K] = fabrica(K).gcv(X_ent, penalizacion)
        except ValueError:
            continue
    if not tabla:
        raise ValueError("Ningun K candidato es valido para esta base y grilla.")
    return min(tabla, key=tabla.get), tabla
