"""Días atípicos de una serie de curvas: feriados, cortes, errores de registro.

Sólo para la sensibilidad ex post (sección 5 de los notebooks): usa la serie completa,
incluida la prueba, así que nunca entra al entrenamiento ni a la selección.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = ["atipicos"]


def atipicos(X, unidades, tau, umbral: float = 4.0, semanas: int = 4) -> pd.DataFrame:
    """Días cuyo nivel ∫X_t se aleja del de su mismo día de la semana (mediana de +-`semanas`
    semanas) más de `umbral` desviaciones robustas: feriados, cortes, errores de registro."""
    nivel = pd.Series(np.asarray(X, float) @ pesos_normalizados(tau), index=pd.DatetimeIndex(unidades))
    vecinos = [nivel.shift(7 * k, freq="D").reindex(nivel.index)
               for k in range(-semanas, semanas + 1) if k]
    r = nivel - pd.concat(vecinos, axis=1).median(axis=1)
    z = (r - r.median()) / (1.4826 * (r - r.median()).abs().median())
    z = z[z.abs() > umbral].sort_index()
    return pd.DataFrame({"dia": z.index, "z": z.to_numpy(), "dia_semana": z.index.day_name()})
