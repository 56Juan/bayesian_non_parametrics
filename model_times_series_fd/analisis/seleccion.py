"""Selección del conjunto de trabajo sobre una serie cruda fecha × columnas: rango de fechas y
columnas. No rellena ni transforma."""

from __future__ import annotations

import pandas as pd

__all__ = ["columnas_activas", "seleccionar"]


def columnas_activas(df: pd.DataFrame) -> list:
    """Columnas numéricas sin días vacíos (todo NA) ni días en cero (todo 0) en `df`."""
    D = df.select_dtypes("number")
    dia = D.resample("D")
    vacio = dia.count() == 0
    cero = (dia.sum() == 0) & ~vacio
    return list(D.columns[~(vacio | cero).any()])


def seleccionar(df: pd.DataFrame, desde, hasta, columnas=None) -> pd.DataFrame:
    """Recorta `df` a los días `desde`..`hasta` (inclusive, días completos) y, si se dan,
    a `columnas`."""
    dia = df.index.normalize()
    ini, fin = (pd.Timestamp(f).tz_localize(dia.tz) if dia.tz is not None and pd.Timestamp(f).tz is None
                else pd.Timestamp(f) for f in (desde, hasta))
    sel = df[(dia >= ini.normalize()) & (dia <= fin.normalize())]
    return sel if columnas is None else sel[list(columnas)]
