"""Elección del número de componentes de la FPCA en el FAR de Bosq, sólo con entrenamiento.

* fijo: el número dado.
* varianza: el menor d cuya proporción de varianza explicada (autovalores de C_0 sobre su
  traza) alcanza `varianza`.
* prediccion: el d que minimiza el RMSE_F de pronóstico a `h` pasos sobre el tramo final del
  entrenamiento, con `comun.validar_por_prediccion`. Después el modelo se reajusta con todo el
  entrenamiento.

Ninguno toca la prueba: la FPCA, la media, Psi y el criterio salen de las curvas recibidas.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MODOS", "resolver_modo", "componentes_por_varianza"]

MODOS = ("fijo", "varianza", "prediccion")


def resolver_modo(fijo, criterio, nombre_fijo: str = "componentes") -> str:
    """'fijo' si se da el número de componentes; si no, `criterio` (por defecto 'varianza')."""
    if fijo is not None:
        if criterio not in (None, "fijo"):
            raise ValueError(f"Con {nombre_fijo} dado el criterio es 'fijo'; recibido {criterio!r}.")
        return "fijo"
    if criterio is None:
        return "varianza"
    if criterio == "fijo":
        raise ValueError(f"criterio='fijo' requiere {nombre_fijo}.")
    if criterio not in MODOS:
        raise ValueError(f"criterio debe ser uno de {MODOS}; recibido {criterio!r}.")
    return criterio


def componentes_por_varianza(valores_singulares, varianza: float,
                             max_componentes: int | None = None) -> tuple[int, np.ndarray]:
    """(d, varianza acumulada): d = menor k con proporción acumulada >= `varianza`."""
    if not 0 < varianza <= 1:
        raise ValueError("varianza debe estar en (0, 1].")
    s2 = np.asarray(valores_singulares, dtype=float) ** 2
    acum = np.cumsum(s2) / s2.sum()
    d = int(np.searchsorted(acum, varianza - 1e-12)) + 1
    if max_componentes is not None:
        d = min(d, int(max_componentes))
    return max(1, min(d, s2.size)), acum
