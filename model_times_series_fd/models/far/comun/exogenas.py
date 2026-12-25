"""Matriz de variables exógenas escalares, con una fila por día.

Los modelos las incluyen como regresión con errores dependientes:

    X_t(τ) = mu(τ) + sum_k beta_k(τ) (z_{t,k} - z̄_k) + U_t(τ),

con U_t el FAR (o el SARIMA funcional). Lo implementa `comun.interfaz.ModeloFAR`.

Funciones
---------
- `matriz_exogenas(exogenas, ...)`: valida las exógenas y las pasa a matriz, con sus nombres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["matriz_exogenas"]


def matriz_exogenas(exogenas, filas: int | None = None) -> tuple[np.ndarray, list[str] | None]:
    """Valida las exógenas y las pasa a matriz.

    Parámetros
    ----------
    exogenas : pd.DataFrame, pd.Series o array-like (n, q) o (n,)
        Una fila por día y una columna por variable; las categorías, como variables 0/1 (ver
        `analisis.exogenas_calendario`).
    filas : int o None, por defecto None
        Número de filas exigido.

    Devuelve
    --------
    tuple[np.ndarray, list[str] o None]
        (Z (n, q), nombres de las columnas; None si no los trae).

    Restricciones
    -------------
    - Numéricas y sin NaN ni infinitos, con `filas` filas (ValueError).
    """
    if isinstance(exogenas, pd.Series):
        exogenas = exogenas.to_frame()
    nombres = [str(c) for c in exogenas.columns] if isinstance(exogenas, pd.DataFrame) else None
    Z = np.asarray(exogenas, dtype=float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    if Z.ndim != 2 or not np.isfinite(Z).all():
        raise ValueError("Las exógenas deben ser una matriz (días, variables) sin NaN ni infinitos.")
    if filas is not None and Z.shape[0] != filas:
        raise ValueError(f"Las exógenas deben tener {filas} filas; recibidas {Z.shape[0]}.")
    return Z, nombres
