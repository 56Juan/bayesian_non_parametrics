"""Diagnosticos de varianza: QLIKE funcional y Ljung-Box (no son metricas de la tesis).

Funciones
---------
- `qlike_f(Y_obs, S2, tau, ...)`: calcula la QLIKE funcional media, la pérdida para comparar
  varianzas.
- `ljung_box(x, ...)`: prueba la autocorrelación de una serie escalar.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from ...utils.quadrature import pesos_normalizados

__all__ = ["qlike_f", "ljung_box"]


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
    Y, S2 = np.atleast_2d(Y_obs), np.atleast_2d(S2)
    w = pesos_normalizados(tau, pesos_tau)
    return float(((Y**2 / S2 + np.log(S2)) @ w).mean())


def ljung_box(x, rezagos: int = 10) -> tuple[float, float]:
    """Prueba de Ljung-Box de autocorrelación de una serie escalar.

    Parámetros
    ----------
    x : array-like (n,)
        Serie en orden temporal; se centra internamente.
    rezagos : int, por defecto 10
        Número de autocorrelaciones que se prueban a la vez.

    Devuelve
    --------
    tuple[float, float]
        (Q, p-valor), con una ji-cuadrado de `rezagos` grados de libertad.

    Restricciones
    -------------
    - 1 <= rezagos < n; aquí no se valida (la versión de `fit.pruebas` sí).
    - Una serie constante o con NaN da un resultado NaN.
    """
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = x.size
    den = float(x @ x)
    rho = np.array([x[k:] @ x[:-k] / den for k in range(1, rezagos + 1)])
    Q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, rezagos + 1)))
    return float(Q), float(chi2.sf(Q, rezagos))
