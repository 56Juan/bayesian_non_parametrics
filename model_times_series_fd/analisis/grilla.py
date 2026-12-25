"""Grilla regular de una serie cruda con cambio de hora.

Funciones
---------
- `a_reloj_local(df)`: lleva la serie a la hora del reloj local, con todos los días del mismo
  largo.
- `a_curvas(serie)`: arma la matriz de curvas (día × hora) de una columna.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["a_curvas", "a_reloj_local"]


def a_reloj_local(df: pd.DataFrame) -> pd.DataFrame:
    """Lleva un índice con zona horaria a la hora del reloj local, con días del mismo largo.

    Usa el paso más frecuente de la serie. La hora repetida al atrasar el reloj (25 h) se promedia;
    la que no existe al adelantarlo (23 h) queda NA.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda con `DatetimeIndex` ordenado, normalmente con zona horaria.

    Devuelve
    --------
    pd.DataFrame
        La serie con índice sin zona y calendario completo de días enteros; si el índice no tenía
        zona, `df` sin cambios.

    Restricciones
    -------------
    - Las columnas deben ser numéricas, porque las horas repetidas se promedian.
    - No imputa: la hora inexistente queda NaN y se trata en `analisis.imputacion`.
    """
    i = df.index
    if i.tz is None:
        return df
    D = df.groupby(i.tz_localize(None)).mean()
    paso = D.index.to_series().diff().mode().iloc[0]
    ini, fin = D.index[0].normalize(), D.index[-1].normalize() + pd.Timedelta(days=1)
    return D.reindex(pd.date_range(ini, fin, freq=paso, inclusive="left"))


def a_curvas(serie: pd.Series) -> pd.DataFrame:
    """Matriz de curvas de una columna con grilla regular.

    Parámetros
    ----------
    serie : pd.Series
        Columna con `DatetimeIndex` en hora de reloj, sin instantes repetidos.

    Devuelve
    --------
    pd.DataFrame
        Una fila por día (índice `fecha`) y una columna por hora del reloj (`HH:MM`), G columnas.

    Restricciones
    -------------
    - ValueError si hay dos valores para el mismo día y hora: con cambio de hora, pasar antes por
      `a_reloj_local`.
    - Los puntos ausentes quedan NaN; no se imputan.
    - La resolución es de minutos: los segundos se ignoran al nombrar las columnas.
    """
    dia = serie.index.normalize()
    hora = serie.index.strftime("%H:%M")
    C = pd.DataFrame({"dia": dia, "hora": hora, "v": serie.to_numpy()}).pivot(
        index="dia", columns="hora", values="v")
    return C.rename_axis(index="fecha", columns=None)
