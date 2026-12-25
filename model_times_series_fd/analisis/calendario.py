"""Feriados nacionales de Chile, para la sensibilidad de la evaluación sin ellos.

Aproximación sin interferiados ni elecciones: fechas fijas, Semana Santa (dateutil.easter),
San Pedro y San Pablo y Encuentro de Dos Mundos trasladados al lunes (ley 19.668: martes a
jueves al lunes de esa semana, viernes al lunes siguiente), Iglesias Evangélicas desde 2008
(ley 20.299: martes al viernes anterior, miércoles al viernes siguiente) y Pueblos Indígenas
desde 2021 (solsticio, tabla). Verificar contra el calendario oficial antes de citar.
"""

from __future__ import annotations

import pandas as pd
from dateutil.easter import easter

__all__ = ["feriados_chile"]

_FIJOS = ["01-01", "05-01", "05-21", "07-16", "08-15", "09-18", "09-19", "11-01", "12-08", "12-25"]
_PUEBLOS_INDIGENAS = {2021: 21, 2022: 21, 2023: 21, 2024: 20, 2025: 20, 2026: 21}


def _al_lunes(f: pd.Timestamp) -> pd.Timestamp:
    d = f.dayofweek                                          # 0 lunes
    if d in (1, 2, 3):
        return f - pd.Timedelta(days=d)
    if d == 4:
        return f + pd.Timedelta(days=3)
    return f


def feriados_chile(anios) -> pd.DatetimeIndex:
    """Días feriados nacionales de los años dados (ver el módulo: aproximación)."""
    dias = []
    for a in anios:
        a = int(a)
        dias += [pd.Timestamp(f"{a}-{md}") for md in _FIJOS]
        pascua = pd.Timestamp(easter(a))
        dias += [pascua - pd.Timedelta(days=2), pascua - pd.Timedelta(days=1)]
        dias += [_al_lunes(pd.Timestamp(f"{a}-06-29")), _al_lunes(pd.Timestamp(f"{a}-10-12"))]
        if a >= 2008:
            f = pd.Timestamp(f"{a}-10-31")
            dias.append(f + pd.Timedelta(days={1: -4, 2: 2}.get(f.dayofweek, 0)))
        if a in _PUEBLOS_INDIGENAS:
            dias.append(pd.Timestamp(f"{a}-06-{_PUEBLOS_INDIGENAS[a]}"))
    return pd.DatetimeIndex(sorted(set(dias)))
