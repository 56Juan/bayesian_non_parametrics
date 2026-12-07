"""Elección del número de componentes de la FPCA en el FAR: dos modos, sólo con entrenamiento.

* varianza: el menor d cuya proporción de varianza explicada (autovalores de C_0 sobre su
  traza) alcanza `varianza`.
* prediccion: el d que minimiza el RMSE_F de pronóstico a `h` pasos sobre el tramo final del
  entrenamiento (validación hacia adelante; con `pliegues` > 1, ventana expansiva sobre
  bloques consecutivos). Después el modelo se reajusta con todo el entrenamiento.

Ninguno toca la prueba: la FPCA, la media, Psi y el criterio salen de las curvas recibidas.
"""

from __future__ import annotations

import numpy as np

from ...fit.metricas import rmse_f

__all__ = ["MODOS", "resolver_modo", "componentes_por_varianza", "bloques_de_validacion",
           "validar_por_prediccion"]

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

    `construir(c)` devuelve un modelo sin ajustar (interfaz FAR1Bosq / FARp). Los candidatos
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
