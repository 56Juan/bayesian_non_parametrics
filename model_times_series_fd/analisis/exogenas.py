"""Variables exógenas de calendario, como categorías 0/1.

Se conocen de antemano para cualquier fecha, así que usarlas al pronosticar no es look-ahead.

Funciones
---------
- `exogenas_calendario(unidades, ...)`: arma las columnas 0/1 del día de la semana, el mes o el
  feriado de cada fecha.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["exogenas_calendario"]

_DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
_VARIABLES = ("dia", "mes", "feriado")


def exogenas_calendario(unidades, variables=("dia",), feriados=None) -> pd.DataFrame:
    """Categorías de calendario de cada fecha, una columna 0/1 por categoría.

    Cada variable deja fuera su primera categoría, la de referencia: el efecto de "domingo" es la
    diferencia con el lunes, y el de "mes_02", con enero.

    Parámetros
    ----------
    unidades : array-like de fechas (n,)
        Fechas, observadas o futuras.
    variables : iterable de str, por defecto ('dia',)
        "dia" (6 columnas; referencia lunes), "mes" (11; referencia enero) y/o "feriado" (1).
    feriados : array-like de fechas o None, por defecto None
        Fechas feriadas, p. ej. `feriados_chile(anios)`; sólo para "feriado".

    Devuelve
    --------
    pd.DataFrame (n, q)
        Columnas 0/1, con las fechas de índice. Las columnas no dependen de las fechas recibidas.

    Restricciones
    -------------
    - `variables` admitidas, al menos una, y `feriados` si se pide "feriado" (ValueError).
    """
    variables = (variables,) if isinstance(variables, str) else tuple(variables)
    if not variables or set(variables) - set(_VARIABLES):
        raise ValueError(f"variables debe salir de {_VARIABLES}; recibido {variables!r}.")
    u = pd.DatetimeIndex(unidades)
    col = {}
    if "dia" in variables:
        col.update({nombre: u.dayofweek == d for d, nombre in enumerate(_DIAS) if d > 0})
    if "mes" in variables:
        col.update({f"mes_{m:02d}": u.month == m for m in range(2, 13)})
    if "feriado" in variables:
        if feriados is None:
            raise ValueError("'feriado' necesita las fechas en `feriados`.")
        col["feriado"] = u.normalize().isin(pd.DatetimeIndex(feriados).normalize())
    return pd.DataFrame(col, index=u).astype(float)
