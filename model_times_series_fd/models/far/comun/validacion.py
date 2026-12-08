"""Validación hacia adelante para elegir hiperparámetros con el entrenamiento.

El candidato que minimiza el RMSE_F de pronóstico a `h` pasos sobre el tramo final del
entrenamiento (con `pliegues` > 1, ventana expansiva sobre bloques consecutivos). La prueba no
se toca: cada candidato se ajusta con las curvas anteriores al bloque que pronostica.
"""

from __future__ import annotations

import numpy as np

from ....fit.metricas import rmse_f

__all__ = ["bloques_de_validacion", "validar_por_prediccion"]


def bloques_de_validacion(n: int, frac_val: float = 0.2, pliegues: int = 1) -> list[tuple[int, int]]:
    """[(a, b)]: ajustar con X[:a] y evaluar sobre X[a:b]; bloques consecutivos al final."""
    if not 0 < frac_val < 1:
        raise ValueError("frac_val debe estar en (0, 1).")
    if pliegues < 1:
        raise ValueError("pliegues debe ser >= 1.")
    n_val = max(int(round(frac_val * n)), 2 * pliegues)
    bordes = np.linspace(n - n_val, n, pliegues + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(bordes[:-1], bordes[1:])]


def validar_por_prediccion(X, tau, construir, candidatos, h: int = 1, modo: str = "iterado",
                           frac_val: float = 0.2, pliegues: int = 1, pesos_tau=None):
    """(mejor, {candidato: RMSE_F}) por pronóstico a h pasos en validación hacia adelante.

    `construir(c)` devuelve un modelo sin ajustar (contrato `ModeloFAR`). Los candidatos
    que no se pueden ajustar con ese tramo se saltan; si ninguno sirve, ValueError.
    """
    if h < 1:
        raise ValueError("h debe ser >= 1.")
    X = np.asarray(X, dtype=float)
    bloques = bloques_de_validacion(X.shape[0], frac_val, pliegues)
    errores = {}
    for c in candidatos:
        obs, pred = [], []
        try:
            for a, b in bloques:
                mod = construir(c).ajustar(X[:a])
                ini = a - h - getattr(mod, "m", 1) + 1
                if ini < 0:
                    raise ValueError("Entrenamiento demasiado corto para este h.")
                pred.append(mod.predecir(X[ini:b - h], h, modo))
                obs.append(X[a:b])
        except ValueError:
            continue
        errores[c] = rmse_f(np.vstack(obs), np.vstack(pred), tau, pesos_tau)
    if not errores:
        raise ValueError("Ningún candidato es ajustable con este entrenamiento.")
    return min(errores, key=errores.get), errores
