"""Regla de varianza del FAR de Bosq: el menor d cuya proporción de varianza explicada
(autovalores de C_0 de entrenamiento sobre su traza) alcanza un umbral.

Funciones
---------
- `componentes_por_varianza(valores_singulares, varianza, ...)`: calcula el menor número de
  componentes que alcanza una proporción de varianza.
"""

from __future__ import annotations

import numpy as np

__all__ = ["componentes_por_varianza"]


def componentes_por_varianza(valores_singulares, varianza: float,
                             max_componentes: int | None = None) -> tuple[int, np.ndarray]:
    """Menor número de componentes que alcanza una proporción de varianza.

    Parámetros
    ----------
    valores_singulares : array-like (r,)
        Valores singulares de las curvas centradas, de mayor a menor.
    varianza : float
        Proporción de varianza a alcanzar, en (0, 1].
    max_componentes : int o None, por defecto None
        Tope de componentes.

    Devuelve
    --------
    tuple[int, np.ndarray]
        (d, varianza acumulada (r,)); d está entre 1 y r.

    Restricciones
    -------------
    - 0 < varianza <= 1 (ValueError).
    - Recibe valores singulares, no autovalores: los eleva al cuadrado.
    - Con `max_componentes` la proporción puede no alcanzarse, sin aviso.
    """
    if not 0 < varianza <= 1:
        raise ValueError("varianza debe estar en (0, 1].")
    s2 = np.asarray(valores_singulares, dtype=float) ** 2
    acum = np.cumsum(s2) / s2.sum()
    d = int(np.searchsorted(acum, varianza - 1e-12)) + 1
    if max_componentes is not None:
        d = min(d, int(max_componentes))
    return max(1, min(d, s2.size)), acum
