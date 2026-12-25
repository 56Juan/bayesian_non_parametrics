"""Lectura de los archivos diarios de Beijing de quotsoft.net (`beijing_all_AAAAMMDD.csv`) desde
data/raw.

Funciones
---------
- `leer_beijing_quotsoft(...)`: lee las lecturas horarias de una variable por estación, con el
  calendario completo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..rutas import RAW_BEIJING_QUOTSOFT

__all__ = ["leer_beijing_quotsoft"]


def _unificar(columnas: list[str], previas: list[str]) -> dict:
    """Nombres nuevos de las estaciones llevados al nombre anterior.

    Desde 2021-01-23 la fuente antepone el distrito ("海淀万柳") y marca el control ("定陵(对照点)"): se
    renombra al nombre anterior ("万柳") cuando éste es sufijo del nuevo.

    Parámetros
    ----------
    columnas : list[str]
        Nombres en el archivo a unificar.
    previas : list[str]
        Nombres usados antes de 2021.

    Devuelve
    --------
    dict[str, str]
        {nombre nuevo: nombre anterior}; sólo las columnas que cambian.

    Restricciones
    -------------
    - Ante varios sufijos posibles gana el más largo.
    - Una estación sin equivalente anterior no aparece en el resultado.
    """
    ren = {}
    for c in columnas:
        base = c.replace("(对照点)", "")
        for p in sorted(previas, key=len, reverse=True):
            if c != p and base.endswith(p):
                ren[c] = p
                break
    return ren


def leer_beijing_quotsoft(variable: str = "PM2.5", ruta=RAW_BEIJING_QUOTSOFT) -> pd.DataFrame:
    """Lecturas horarias de una variable por estación, con el calendario completo.

    Las estaciones renombradas en 2021 conservan el nombre anterior; las nuevas quedan como
    columnas propias.

    Parámetros
    ----------
    variable : str, por defecto 'PM2.5'
        Valor de la columna `type` del archivo: "PM2.5", "PM10", "AQI", ...
    ruta : str o Path, por defecto RAW_BEIJING_QUOTSOFT
        Carpeta con los `beijing_all_AAAAMMDD.csv`.

    Devuelve
    --------
    pd.DataFrame
        Horas × estaciones, en días enteros; NA donde falta la lectura o el archivo del día.

    Restricciones
    -------------
    - FileNotFoundError si no hay archivos, o si ninguno trae `variable`.
    - ValueError si hay horas duplicadas entre archivos.
    - Los valores no numéricos pasan a NA. No rellena ni transforma.
    """
    partes = []
    for f in sorted(Path(ruta).glob("beijing_all_*.csv")):
        with open(f, "rb") as a:
            if not a.read(5) == b"date,":  # día vacío o sin CSV en la fuente
                continue
        d = pd.read_csv(f, encoding="utf-8")
        d = d[d["type"] == variable]
        if d.empty:
            continue
        d.index = pd.to_datetime(d["date"].astype(str)) + pd.to_timedelta(d["hour"], unit="h")
        partes.append(d.drop(columns=["date", "hour", "type"]).apply(pd.to_numeric, errors="coerce"))
    if not partes:
        raise FileNotFoundError(f"No hay archivos beijing_all_*.csv en {ruta}.")
    previas = list(dict.fromkeys(c for p in partes if p.index[0] < pd.Timestamp("2021-01-01")
                                 for c in p.columns))
    partes = [p.rename(columns=_unificar(list(p.columns), previas)) for p in partes]
    D = pd.concat(partes).sort_index()
    if D.index.has_duplicates:
        raise ValueError("Horas duplicadas entre archivos.")
    idx = pd.date_range(D.index[0].floor("D"), D.index[-1].floor("D") + pd.Timedelta("1D"),
                        freq="1h", inclusive="left")
    return D.reindex(idx)
