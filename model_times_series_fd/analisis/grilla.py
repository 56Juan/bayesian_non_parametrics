"""Grilla regular de una serie cruda con cambio de hora."""

from __future__ import annotations

import pandas as pd

__all__ = ["a_curvas", "a_reloj_local"]


def a_reloj_local(df: pd.DataFrame) -> pd.DataFrame:
    """Lleva un índice con zona horaria a la hora del reloj local, con todos los días del mismo
    largo y el paso más frecuente de la serie. La hora repetida al atrasar el reloj (25 h) se
    promedia; la que no existe al adelantarlo (23 h) queda NA."""
    i = df.index
    if i.tz is None:
        return df
    D = df.groupby(i.tz_localize(None)).mean()
    paso = D.index.to_series().diff().mode().iloc[0]
    ini, fin = D.index[0].normalize(), D.index[-1].normalize() + pd.Timedelta(days=1)
    return D.reindex(pd.date_range(ini, fin, freq=paso, inclusive="left"))


def a_curvas(serie: pd.Series) -> pd.DataFrame:
    """Matriz de curvas de una columna con grilla regular: una fila por día y una columna por
    hora del reloj (`HH:MM`), G columnas."""
    dia = serie.index.normalize()
    hora = serie.index.strftime("%H:%M")
    C = pd.DataFrame({"dia": dia, "hora": hora, "v": serie.to_numpy()}).pivot(
        index="dia", columns="hora", values="v")
    return C.rename_axis(index="fecha", columns=None)
