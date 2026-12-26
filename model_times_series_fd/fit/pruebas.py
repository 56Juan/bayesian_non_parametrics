"""Pruebas sobre series de pérdidas y de residuos.

Diebold-Mariano (Diebold y Mariano, 1995) lleva la corrección de muestra finita de Harvey,
Leybourne y Newbold (1997): varianza de largo plazo con h - 1 rezagos y núcleo uniforme,
estadístico escalado y t con n - 1 gl. Ljung-Box se aplica a una serie escalar (p. ej. normas de
residuos).

Funciones
---------
- `diebold_mariano(perdida_a, perdida_b, ...)`: prueba la igualdad de precisión de dos pronósticos.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["diebold_mariano"]


def diebold_mariano(perdida_a, perdida_b, h: int = 1, nucleo: str = "uniforme") -> tuple[float, float]:
    """Prueba de igualdad de precisión de dos pronósticos (Diebold-Mariano, con corrección HLN).

    Trabaja sobre d_t = perdida_a - perdida_b. Un estadístico < 0 indica que `a` tiene menor
    pérdida media. nucleo="uniforme" es el de DM-HLN; "bartlett" (pesos 1 - k/h) asegura varianza
    positiva. Si la varianza uniforme sale no positiva se usa Bartlett.

    Parámetros
    ----------
    perdida_a : array-like (n,)
        Pérdida por origen del pronóstico `a`.
    perdida_b : array-like (n,)
        Pérdida por origen del pronóstico `b`, en los mismos orígenes.
    h : int, por defecto 1
        Horizonte del pronóstico: la varianza de largo plazo usa h - 1 rezagos.
    nucleo : {"uniforme", "bartlett"}, por defecto 'uniforme'
        Pesos de las autocovarianzas.

    Devuelve
    --------
    tuple[float, float]
        (estadístico, p-valor bilateral), con una t de n - 1 grados de libertad; (nan, nan) si la
        varianza no es positiva (p. ej. pérdidas idénticas).

    Restricciones
    -------------
    - Las pérdidas deben ser series 1D del mismo largo, con al menos 3 valores (ValueError).
    - `h` >= 1 y `nucleo` uno de los dos admitidos (ValueError).
    - Supone d_t estacionaria y orígenes consecutivos en el tiempo.
    - No filtra NaN: un valor faltante invalida el resultado.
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
        """Varianza de largo plazo de d_t con los pesos dados.

        Parámetros
        ----------
        pesos : np.ndarray (h - 1,)
            Peso de cada autocovarianza, de rezago 1 a h - 1.

        Devuelve
        --------
        float
            gam_0 + 2 Σ_k pesos_k gam_k.

        Restricciones
        -------------
        - Con pesos uniformes puede salir negativa; quien llama decide el reemplazo.
        """
        return gam[0] + 2 * np.sum(pesos * gam[1:])

    k = np.arange(1, h)
    v = varianza(np.ones(h - 1) if nucleo == "uniforme" else 1 - k / h)
    if v <= 0:
        v = varianza(1 - k / h)
    if v <= 0:
        return float("nan"), float("nan")
    est = d.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(est), float(2 * stats.t.sf(abs(est), n - 1))
