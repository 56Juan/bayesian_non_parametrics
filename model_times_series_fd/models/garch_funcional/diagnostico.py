"""Diagnosticos de varianza: QLIKE funcional y Ljung-Box (no son metricas de la tesis).

Funciones
---------
- `perdida_qlike(Y, S2, tau, ...)`: calcula la QLIKE funcional de cada día.
- `qlike_f(Y_obs, S2, tau, ...)`: calcula la QLIKE funcional media, la pérdida para comparar
  varianzas.

`ljung_box` es la de `fit.pruebas`; se deja importable desde aquí.
"""

from __future__ import annotations

import numpy as np

from ...fit.pruebas import ljung_box
from ...utils.quadrature import pesos_normalizados

__all__ = ["perdida_qlike", "qlike_f", "ljung_box"]


def perdida_qlike(Y, S2, tau, pesos_tau=None) -> np.ndarray:
    """QLIKE funcional por día: ∫ (y² / σ² + log σ²) dτ.

    Parámetros
    ----------
    Y : array-like (n, G)
        Curvas de innovación.
    S2 : array-like (n, G)
        Varianza condicional, alineada con Y.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    np.ndarray (n,)
        Pérdida de cada día; menor es mejor.

    Restricciones
    -------------
    - S2 estrictamente positiva; no se valida (da infinito o NaN).
    """
    w = pesos_normalizados(tau, pesos_tau)
    Y, S2 = np.atleast_2d(Y), np.atleast_2d(S2)
    return (Y**2 / S2 + np.log(S2)) @ w


def qlike_f(Y_obs, S2, tau, pesos_tau=None) -> float:
    """QLIKE funcional: media sobre t de ∫ (y² / sigma² + log sigma²) dτ.

    Pérdida para comparar pronósticos de varianza; no es una métrica de la tesis.

    Parámetros
    ----------
    Y_obs : array-like (n, G)
        Curvas de innovación observadas.
    S2 : array-like (n, G)
        Varianza condicional pronosticada, alineada con `Y_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    float
        QLIKE medio; menor es mejor. Puede ser negativo.

    Restricciones
    -------------
    - S2 estrictamente positiva; no se valida (da infinito o NaN).
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    """
    return float(perdida_qlike(Y_obs, S2, tau, pesos_tau).mean())
