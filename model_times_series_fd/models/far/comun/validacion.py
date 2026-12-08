"""Validación hacia adelante para elegir hiperparámetros con el entrenamiento.

El candidato que minimiza el RMSE_F de pronóstico a `h` pasos sobre el tramo final del
entrenamiento (con `pliegues` > 1, ventana expansiva sobre bloques consecutivos). La prueba no
se toca: cada candidato se ajusta con las curvas anteriores al bloque que pronostica.
"""

from __future__ import annotations

import numpy as np

from ....fit.metricas import rmse_f
from .seleccion import Seleccion

__all__ = ["bloques_de_validacion", "validar_por_prediccion", "seleccionar_por_validacion"]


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
                           frac_val: float = 0.2, pliegues: int = 1, pesos_tau=None,
                           rtol: float = 1e-9):
    """(mejor, {candidato: RMSE_F}) por pronóstico a h pasos en validación hacia adelante.

    `construir(c)` devuelve un modelo sin ajustar (contrato `ModeloFAR`). Los candidatos
    que no se pueden ajustar con ese tramo (o dan un error no finito) se saltan; si ninguno
    sirve, ValueError. Gana el primero, en el orden de `candidatos`, con error <= mínimo *
    (1 + rtol): un empate numérico (p. ej. d o k sobre el rango de las curvas) no elige al
    candidato mayor por redondeo.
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
    validos = {c: e for c, e in errores.items() if np.isfinite(e)}
    if not validos:
        raise ValueError("Ningún candidato es ajustable con este entrenamiento.")
    minimo = min(validos.values())
    return next(c for c, e in validos.items() if e <= minimo * (1 + rtol)), errores


def seleccionar_por_validacion(X, dominio, construir, candidatos, criterio: str = "prediccion",
                               parametros=("d",), frac_val: float = 0.2, pliegues: int = 1,
                               h_val: int = 1) -> tuple[object, Seleccion]:
    """(elegido, `Seleccion`) con `validar_por_prediccion` a `h_val` pasos, modo iterado.

    Con un solo candidato y criterio "fijo" o "varianza" evalúa la regla misma: `construir`
    debe rehacerla en cada bloque. Si ningún candidato es ajustable, rmse_val es nan.
    """
    candidatos = list(candidatos)
    validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues), h_val=int(h_val))
    try:
        elegido, errores = validar_por_prediccion(X, dominio, construir, candidatos, h_val,
                                                  "iterado", frac_val, pliegues)
    except ValueError:
        if criterio == "prediccion":
            raise
        elegido, errores = candidatos[0], {}
    return elegido, Seleccion.de_validacion(criterio, elegido, errores, candidatos, validacion,
                                            parametros)
