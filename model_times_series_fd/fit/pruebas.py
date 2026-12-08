"""Pruebas sobre series de pérdidas y de residuos.

* `diebold_mariano`: igualdad de precisión de dos pronósticos (Diebold y Mariano, 1995),
  con la corrección de muestra finita de Harvey, Leybourne y Newbold (1997): varianza de
  largo plazo con h - 1 rezagos y núcleo uniforme, estadístico escalado y t con n - 1 gl.
* `ljung_box`: autocorrelación de una serie escalar (p. ej. normas de residuos).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["diebold_mariano", "ljung_box"]


def diebold_mariano(perdida_a, perdida_b, h: int = 1, nucleo: str = "uniforme") -> tuple[float, float]:
    """(estadístico, p-valor bilateral) para d_t = perdida_a - perdida_b.

    Estadístico < 0: `a` tiene menor pérdida media. nucleo="uniforme" es el de DM-HLN;
    "bartlett" (pesos 1 - k/h) asegura varianza positiva. Si la varianza uniforme sale
    no positiva se usa Bartlett.
    """
    d = np.asarray(perdida_a, dtype=float) - np.asarray(perdida_b, dtype=float)
    if d.ndim != 1 or d.size < 3:
        raise ValueError("Las pérdidas deben ser series 1D de igual largo, con al menos 3 valores.")
    if h < 1:
        raise ValueError("h debe ser >= 1.")
    if nucleo not in ("uniforme", "bartlett"):
        raise ValueError("nucleo debe ser 'uniforme' o 'bartlett'.")
    n = d.size
    dc = d - d.mean()
    gam = np.array([dc[k:] @ dc[:n - k] / n for k in range(h)])

    def varianza(pesos):
        return gam[0] + 2 * np.sum(pesos * gam[1:])

    k = np.arange(1, h)
    v = varianza(np.ones(h - 1) if nucleo == "uniforme" else 1 - k / h)
    if v <= 0:
        v = varianza(1 - k / h)
    if v <= 0:
        return float("nan"), float("nan")
    est = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(est), float(2 * stats.t.sf(abs(est), n - 1))


def ljung_box(x, rezagos: int = 10) -> tuple[float, float]:
    """(Q, p-valor) de Ljung-Box con `rezagos` autocorrelaciones."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    if rezagos < 1 or rezagos >= n:
        raise ValueError("rezagos debe estar entre 1 y n - 1.")
    den = float(x @ x)
    k = np.arange(1, rezagos + 1)
    rho = np.array([x[j:] @ x[:-j] / den for j in k])
    Q = n * (n + 2) * np.sum(rho**2 / (n - k))
    return float(Q), float(stats.chi2.sf(Q, rezagos))
