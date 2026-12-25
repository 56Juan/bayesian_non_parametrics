"""Validación común de las curvas que reciben los modelos.

Funciones
---------
- `curvas(X, G, ...)`: valida X como matriz (n, G) de floats sin NaN ni infinitos.
"""

from __future__ import annotations

import numpy as np

__all__ = ["curvas"]


def curvas(X, G: int, nombre: str = "X") -> np.ndarray:
    """X como matriz (n, G) de floats finitos; una curva suelta (G,) pasa a (1, G).

    Parámetros
    ----------
    X : array-like (n, G) o (G,)
        Curvas a validar.
    G : int
        Puntos de la grilla.
    nombre : str, por defecto 'X'
        Cómo se llama la matriz en los mensajes de error.

    Devuelve
    --------
    np.ndarray (n, G)
        Las curvas, sin copiar si ya tenían esa forma y tipo.

    Restricciones
    -------------
    - ValueError si el número de columnas no es G.
    - ValueError si hay NaN o infinitos; el mensaje da cuántos son y las primeras filas.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != G:
        raise ValueError(f"{nombre} debe ser (n, {G}); recibido {X.shape}.")
    malo = ~np.isfinite(X)
    if malo.any():
        filas = np.flatnonzero(malo.any(axis=1))
        raise ValueError(f"{nombre} tiene {int(malo.sum())} valores NaN o infinitos en {filas.size} "
                         f"curvas (primeras filas: {filas[:5].tolist()}).")
    return X
