"""Validación hacia adelante para elegir hiperparámetros con el entrenamiento.

El candidato que minimiza el RMSE_F de pronóstico a `h` pasos (con varios h, el promedio de
los RMSE_F de cada uno) sobre el tramo final del entrenamiento (con `pliegues` > 1, ventana expansiva sobre bloques consecutivos). La prueba no
se toca: cada candidato se ajusta con las curvas anteriores al bloque que pronostica.

Lo que se estime fuera del modelo con el entrenamiento (p. ej. la media semanal que se resta)
también debe salir sólo de las filas anteriores a cada bloque: `pliegue(a)` (n, G) es lo que
se suma a X en el bloque que empieza en a (S - S_a, ver `pipelines.etapas.CorreccionSemanal`).
"""

from __future__ import annotations

import numpy as np

from ....fit.metricas import rmse_f
from .seleccion import Seleccion

__all__ = ["bloques_de_validacion", "horizontes_validacion", "validar_por_prediccion",
           "seleccionar_por_validacion"]


def horizontes_validacion(h) -> tuple[int, ...]:
    """h de validación como tupla ordenada sin repetidos: un entero o varios (p. ej. (1, 2, 3))."""
    hs = (h,) if np.isscalar(h) else tuple(h)
    if not hs or any(int(x) != x or x < 1 for x in hs):
        raise ValueError("h debe ser un entero >= 1 o una secuencia de ellos.")
    return tuple(sorted({int(x) for x in hs}))


def _h_guardado(h):
    """Como se guarda en `Seleccion.validacion`: entero si es uno solo."""
    hs = horizontes_validacion(h)
    return hs[0] if len(hs) == 1 else hs


def bloques_de_validacion(n: int, frac_val: float = 0.2, pliegues: int = 1) -> list[tuple[int, int]]:
    """[(a, b)]: ajustar con X[:a] y evaluar sobre X[a:b]; bloques consecutivos al final."""
    if not 0 < frac_val < 1:
        raise ValueError("frac_val debe estar en (0, 1).")
    if pliegues < 1:
        raise ValueError("pliegues debe ser >= 1.")
    n_val = max(int(round(frac_val * n)), 2 * pliegues)
    bordes = np.linspace(n - n_val, n, pliegues + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(bordes[:-1], bordes[1:])]


def validar_por_prediccion(X, tau, construir, candidatos, h=1,
                           frac_val: float = 0.2, pliegues: int = 1, pesos_tau=None,
                           rtol: float = 1e-9, pliegue=None):
    """(mejor, {candidato: RMSE_F}) por pronóstico iterado a h pasos en validación hacia adelante.

    `h`: un entero o varios; con varios, el error de un candidato es el promedio de sus RMSE_F
    a cada h (mismos bloques).

    `construir(c)` devuelve un modelo sin ajustar (contrato `ModeloFAR`). Los candidatos
    que no se pueden ajustar con ese tramo (o dan un error no finito) se saltan; si ninguno
    sirve, ValueError. Gana el primero, en el orden de `candidatos`, con error <= mínimo *
    (1 + rtol): un empate numérico (p. ej. d o k sobre el rango de las curvas) no elige al
    candidato mayor por redondeo. `pliegue(a)` (n, G), si se da, se suma a X en el bloque que
    empieza en a: el ajuste, los orígenes y los objetivos de ese bloque usan X + pliegue(a).
    """
    hs = horizontes_validacion(h)
    X = np.asarray(X, dtype=float)
    bloques = bloques_de_validacion(X.shape[0], frac_val, pliegues)
    Xs = {a: X if pliegue is None else X + np.asarray(pliegue(a), dtype=float)[:X.shape[0]]
          for a, _ in bloques}
    errores = {}
    for c in candidatos:
        obs, pred = {k: [] for k in hs}, {k: [] for k in hs}
        try:
            for a, b in bloques:
                Xa = Xs[a]
                mod = construir(c).ajustar(Xa[:a])
                for k in hs:
                    ini = a - k - getattr(mod, "m", 1) + 1
                    if ini < 0:
                        raise ValueError("Entrenamiento demasiado corto para este h.")
                    pred[k].append(mod.predecir(Xa[ini:b - k], k))
                    obs[k].append(Xa[a:b])
        except ValueError:
            continue
        errores[c] = float(np.mean([rmse_f(np.vstack(obs[k]), np.vstack(pred[k]), tau, pesos_tau)
                                    for k in hs]))
    validos = {c: e for c, e in errores.items() if np.isfinite(e)}
    if not validos:
        raise ValueError("Ningún candidato es ajustable con este entrenamiento.")
    minimo = min(validos.values())
    return next(c for c, e in validos.items() if e <= minimo * (1 + rtol)), errores


def seleccionar_por_validacion(X, dominio, construir, candidatos, criterio: str = "prediccion",
                               parametros=("d",), frac_val: float = 0.2, pliegues: int = 1,
                               h_val=1, pliegue=None) -> tuple[object, Seleccion]:
    """(elegido, `Seleccion`) con `validar_por_prediccion` a `h_val` pasos (uno o varios).

    Con un solo candidato y criterio "fijo" o "varianza" evalúa la regla misma: `construir`
    debe rehacerla en cada bloque. Si ningún candidato es ajustable, rmse_val es nan.
    `pliegue`: ver `validar_por_prediccion`.
    """
    candidatos = list(candidatos)
    validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues), h_val=_h_guardado(h_val))
    try:
        elegido, errores = validar_por_prediccion(X, dominio, construir, candidatos, h_val,
                                                  frac_val, pliegues, pliegue=pliegue)
    except ValueError:
        if criterio == "prediccion":
            raise
        elegido, errores = candidatos[0], {}
    return elegido, Seleccion.de_validacion(criterio, elegido, errores, candidatos, validacion,
                                            parametros)
