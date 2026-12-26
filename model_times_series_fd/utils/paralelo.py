"""Reparto de tareas independientes en procesos.

Funciones
---------
- `repartir(funcion, tareas, procesos)`: aplica una función a cada tarea, en serie o en procesos.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

__all__ = ["repartir"]

_HILOS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def repartir(funcion, tareas, procesos: int | None = None) -> list:
    """Aplica `funcion(*tarea)` a cada tarea, en serie o en varios procesos.

    Parámetros
    ----------
    funcion : callable
        Función a aplicar.
    tareas : iterable de tuple
        Argumentos de cada llamada.
    procesos : int o None, por defecto None
        Procesos a la vez; None o 1 trabaja en serie.

    Devuelve
    --------
    list
        Un resultado por tarea, en el mismo orden.

    Restricciones
    -------------
    - Con varios procesos, la función y los argumentos deben poder serializarse (nada de lambdas).
    - Cada proceso usa un solo hilo de álgebra lineal, para no sobrecargar el equipo.
    - En un script de Windows, llamar bajo `if __name__ == "__main__"`; en un notebook no hace falta.
    """
    tareas = list(tareas)
    if not procesos or procesos == 1 or len(tareas) < 2:
        return [funcion(*t) for t in tareas]
    antes = {v: os.environ.get(v) for v in _HILOS}
    os.environ.update(dict.fromkeys(_HILOS, "1"))
    try:
        with ProcessPoolExecutor(min(int(procesos), len(tareas))) as ex:
            return [f.result() for f in [ex.submit(funcion, *t) for t in tareas]]
    finally:
        for v, valor in antes.items():
            if valor is None:
                del os.environ[v]
            else:
                os.environ[v] = valor
