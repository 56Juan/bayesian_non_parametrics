"""Polinomios de rezagos del SARIMA funcional: matrices por rezago y diferencias.

Un polinomio multiplicativo se guarda expandido, {l: C_l}:

    (I - sum_i R_i B^i)(I - sum_j E_j B^{js}) = I - sum_l C_l B^l,

con R_i el operador regular, E_j el estacional y C_{i+js} = -R_i E_j el cruce.

Funciones
---------
- `expandir(regular, estacional, s)`: matrices C_l del producto.
- `gradiente_factores(grad, regular, estacional, s)`: lleva el gradiente en C_l a R_i y E_j.
- `coef_diferencia(d, D, s)`: coeficientes de (1 - B)^d (1 - B^s)^D.
- `diferenciar(X, delta)`: aplica la diferencia a las filas de X.
- `radio(C)`: radio espectral de la matriz compañera.
"""

from __future__ import annotations

import numpy as np

__all__ = ["expandir", "gradiente_factores", "coef_diferencia", "diferenciar", "radio"]


def expandir(regular, estacional, s: int) -> dict:
    """Matrices C_l del producto de los factores regular y estacional.

    Parámetros
    ----------
    regular, estacional : list[np.ndarray (k, k)]
        R_1..R_p y E_1..E_P; pueden ser vacías.
    s : int
        Período estacional.

    Devuelve
    --------
    dict[int, np.ndarray (k, k)]
        {rezago: C_l}, sólo los rezagos presentes.

    Restricciones
    -------------
    - El orden importa: las matrices no conmutan y el factor regular va a la izquierda.
    """
    C = {}
    for i, R in enumerate(regular, 1):
        C[i] = C.get(i, 0) + R
    for j, E in enumerate(estacional, 1):
        C[j * s] = C.get(j * s, 0) + E
        for i, R in enumerate(regular, 1):
            C[i + j * s] = C.get(i + j * s, 0) - R @ E
    return C


def gradiente_factores(grad: dict, regular, estacional, s: int) -> tuple[list, list]:
    """Regla de la cadena de `expandir`: del gradiente en C_l al de R_i y E_j.

    Parámetros
    ----------
    grad : dict[int, np.ndarray (k, k)]
        Gradiente respecto de cada C_l.
    regular, estacional : list[np.ndarray (k, k)]
        Factores en que se evalúa.
    s : int
        Período estacional.

    Devuelve
    --------
    tuple[list, list]
        Gradientes respecto de cada R_i y de cada E_j.

    Restricciones
    -------------
    - `grad` debe traer todos los rezagos de `expandir`.
    """
    gR = [grad[i] - sum((grad[i + j * s] @ E.T for j, E in enumerate(estacional, 1)), 0)
          for i in range(1, len(regular) + 1)]
    gE = [grad[j * s] - sum((R.T @ grad[i + j * s] for i, R in enumerate(regular, 1)), 0)
          for j in range(1, len(estacional) + 1)]
    return gR, gE


def coef_diferencia(d: int, D: int, s: int) -> np.ndarray:
    """Coeficientes de (1 - B)^d (1 - B^s)^D.

    Parámetros
    ----------
    d, D : int
        Diferencias regulares y estacionales.
    s : int
        Período estacional.

    Devuelve
    --------
    np.ndarray (d + D s + 1,)
        delta_0 = 1, delta_1, ...; [1.] sin diferencias.

    Restricciones
    -------------
    - d, D >= 0 y s >= 1; no se valida.
    """
    c, est = np.ones(1), np.zeros(s + 1)
    est[0], est[-1] = 1.0, -1.0
    for _ in range(d):
        c = np.convolve(c, [1.0, -1.0])
    for _ in range(D):
        c = np.convolve(c, est)
    return c


def diferenciar(X, delta) -> np.ndarray:
    """Aplica la diferencia a las filas de X.

    Parámetros
    ----------
    X : np.ndarray (n, G)
        Curvas en orden temporal.
    delta : np.ndarray (nd + 1,)
        Los de `coef_diferencia`.

    Devuelve
    --------
    np.ndarray (n - nd, G)
        sum_l delta_l X_{t-l}, desde t = nd.

    Restricciones
    -------------
    - n > nd; no se valida.
    """
    n, nd = X.shape[0], delta.size - 1
    return sum(c * X[nd - l:n - l] for l, c in enumerate(delta) if c != 0)


def radio(C: dict) -> float:
    """Radio espectral de la matriz compañera de I - sum_l C_l B^l.

    Parámetros
    ----------
    C : dict[int, np.ndarray (k, k)]
        Matrices por rezago.

    Devuelve
    --------
    float
        < 1 si el polinomio es estable (AR estacionario, MA invertible); 0 si no hay rezagos.

    Restricciones
    -------------
    - El costo crece como (k * rezago máximo)³.
    """
    if not C:
        return 0.0
    L, k = max(C), next(iter(C.values())).shape[0]
    M = np.zeros((k * L, k * L))
    for l, A in C.items():
        M[:k, (l - 1) * k:l * k] = A
    M[k:, :-k] = np.eye(k * (L - 1))
    return float(np.max(np.abs(np.linalg.eigvals(M))))
