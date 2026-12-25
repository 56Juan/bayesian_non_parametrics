"""Lectura de la demanda real del Sistema Eléctrico Nacional de Chile (API SIP del Coordinador,
`demanda_real_AAAAMM.csv`) desde data/raw.

Funciones
---------
- `leer_demanda_chile(...)`: lee la demanda real horaria del SEN en hora local de Chile, con el
  calendario completo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..rutas import RAW_DEMANDA_CHILE

__all__ = ["ZONA_CHILE", "leer_demanda_chile"]

ZONA_CHILE = "America/Santiago"


def _instantes(fecha: pd.Series, hora: pd.Series) -> pd.DatetimeIndex:
    """Instante de cada lectura, con el cambio de hora resuelto.

    `hora` k (1..25) es la hora de reloj local k-1 del día. El día de 25 horas (fin del horario de
    verano) repite la última hora de reloj: la 24 es la primera vez (horario de verano) y la 25, la
    segunda.

    Parámetros
    ----------
    fecha : pd.Series de str
        Día de cada lectura, "AAAA-MM-DD".
    hora : pd.Series de int
        Hora de la lectura, de 1 a 25.

    Devuelve
    --------
    pd.DatetimeIndex
        Instantes en `America/Santiago`; NaT si la hora de reloj no existe.

    Restricciones
    -------------
    - Las dos series deben compartir índice, sin repetidos ni NA.
    - Supone que la hora repetida es la última del día, como en Chile.
    """
    reloj = pd.to_datetime(fecha) + pd.to_timedelta(np.minimum(hora, 24) - 1, unit="h")
    dias25 = set(fecha[hora == 25])
    verano = ((hora == 24) & fecha.isin(dias25)).to_numpy()  # sólo cuenta en horas ambiguas
    return pd.DatetimeIndex(reloj).tz_localize(ZONA_CHILE, ambiguous=verano, nonexistent="NaT")


def leer_demanda_chile(ruta=RAW_DEMANDA_CHILE) -> pd.DataFrame:
    """Demanda real horaria del SEN en hora local de Chile, con el calendario completo.

    Las filas con una hora de reloj inexistente (p. ej. 2022-09-11, hora 1) se descartan, porque no
    tienen instante.

    Parámetros
    ----------
    ruta : str o Path, por defecto RAW_DEMANDA_CHILE
        Carpeta con los `demanda_real_AAAAMM.csv`.

    Devuelve
    --------
    pd.DataFrame
        Horas × `demanda` (MWh), con índice en `America/Santiago`; NA donde falta la lectura.

    Restricciones
    -------------
    - FileNotFoundError si no hay archivos; ValueError si hay horas duplicadas.
    - Los días de cambio de hora tienen 23 o 25 filas (los iguala `analisis.a_reloj_local`).
    - No rellena ni transforma.
    """
    archivos = sorted(Path(ruta).glob("demanda_real_*.csv"))
    if not archivos:
        raise FileNotFoundError(f"No hay archivos demanda_real_*.csv en {ruta}.")
    d = pd.concat(pd.read_csv(f) for f in archivos)
    idx = _instantes(d["fecha"].reset_index(drop=True), d["hora"].reset_index(drop=True))
    s = pd.Series(d["demanda"].to_numpy(), index=idx, name="demanda")
    s = s[s.index.notna()]
    if s.index.has_duplicates:
        raise ValueError("Horas duplicadas en la demanda.")
    ini = pd.Timestamp(d["fecha"].min()).tz_localize(ZONA_CHILE, nonexistent="shift_forward")
    fin = (pd.Timestamp(d["fecha"].max()) + pd.Timedelta("1D")).tz_localize(
        ZONA_CHILE, nonexistent="shift_forward")
    cal = pd.date_range(ini.tz_convert("UTC"), fin.tz_convert("UTC"), freq="1h",
                        inclusive="left").tz_convert(ZONA_CHILE)
    return s.sort_index().reindex(cal).to_frame()
