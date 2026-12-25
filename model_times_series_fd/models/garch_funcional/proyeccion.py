"""Base de proyeccion del FGARCH a partir de los datos (Aue, Horvath y Pellatt, 2017, sec. 3).

El paper propone, en vez de una base fija, las autofunciones del nucleo de covarianza de
los cuadrados

    D_n(t, s) = (1/n) sum_i (y_i^2(t) - ybar2(t)) (y_i^2(s) - ybar2(s)),     (3.8)

con M elegido por la proporcion de variabilidad de y^2 que explican (en su simulacion el
primer autovalor explica ~70 %). Las autofunciones salen del entrenamiento y son
ortonormales en L2 con los pesos de cuadratura.

Funciones
---------
- `autofunciones_cuadrados(Y, w)`: calcula las autofunciones de D_n, la covarianza empírica de los
  cuadrados.
- `componentes_por_varianza_cuadrados(lam, varianza, ...)`: calcula cuántas autofunciones alcanzan
  una proporción de la varianza de y².
"""

from __future__ import annotations

import numpy as np

__all__ = ["autofunciones_cuadrados", "componentes_por_varianza_cuadrados"]


def autofunciones_cuadrados(Y, w) -> tuple[np.ndarray, np.ndarray]:
    """Autofunciones de D_n, la covarianza empírica de los cuadrados, en L2(w).

    Es la base que propone el paper (3.8). El signo es determinista: la entrada de mayor módulo de
    cada autofunción es positiva.

    Parámetros
    ----------
    Y : array-like (n, G)
        Curvas de innovación de entrenamiento.
    w : array-like (G,)
        Pesos de cuadratura.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (Phi (G, K), lam (K,)): autofunciones por columna y autovalores decrecientes, con K =
        min(n, G).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - Pesos estrictamente positivos y curvas sin NaN; no se validan.
    - Las autofunciones tienen signos: no garantizan sigma² > 0.
    """
    Y = np.asarray(Y, dtype=float)
    Q = Y**2
    raiz_w = np.sqrt(np.asarray(w, dtype=float))
    Z = (Q - Q.mean(axis=0)) * raiz_w
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    Phi = (Vt / raiz_w).T
    signo = np.sign(Phi[np.abs(Phi).argmax(axis=0), np.arange(Phi.shape[1])])
    signo[signo == 0] = 1.0
    return Phi * signo, s**2 / Q.shape[0]


def componentes_por_varianza_cuadrados(lam, varianza: float, max_componentes: int | None = None
                                       ) -> tuple[int, np.ndarray]:
    """Menor número de autofunciones que alcanza una proporción de la varianza de y².

    Parámetros
    ----------
    lam : array-like (K,)
        Autovalores de D_n, de mayor a menor.
    varianza : float
        Proporción a alcanzar, en (0, 1].
    max_componentes : int o None, por defecto None
        Tope de componentes.

    Devuelve
    --------
    tuple[int, np.ndarray]
        (M, proporción acumulada (K,)); M está entre 1 y K.

    Restricciones
    -------------
    - 0 < varianza <= 1 (ValueError).
    - Con `max_componentes` la proporción puede no alcanzarse, sin aviso.
    """
    if not 0 < varianza <= 1:
        raise ValueError("varianza debe estar en (0, 1].")
    lam = np.asarray(lam, dtype=float)
    acum = np.cumsum(lam) / lam.sum()
    M = int(np.searchsorted(acum, varianza - 1e-12)) + 1
    if max_componentes is not None:
        M = min(M, int(max_componentes))
    return max(1, min(M, lam.size)), acum
