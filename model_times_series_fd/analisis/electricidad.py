"""Carga eléctrica agregada y sus curvas diarias (UCI 321, ElectricityLoadDiagrams20112014).

`carga_agregada` suma los clientes activos en todo el período (primer valor no nulo antes
de `DESDE` y último el día `HASTA`: 159 de 370) y reindexa por el inicio del cuarto de hora.
`corregir_cambio_hora` arregla el cambio de hora, que el archivo trae sin ajustar: en marzo
quedan cuatro cuartos casi en cero (se interpolan y el día queda en `incompleto`); en
octubre, cuatro cuartos con dos horas sumadas (se dividen por dos).

Convención: un día (hora local) tiene G intervalos de `frecuencia`; tau_g = g / G,
g = 1..G, y el valor g es la potencia media del intervalo g en MW (log si `log`). Leer
el archivo crudo (710 MB) toma un minuto; la serie agregada se guarda en `CACHE_ELECTRICIDAD`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..datos import RUTA_ELECTRICIDAD, leer_electricidad
from ..datos.rutas import RAIZ

__all__ = ["CACHE_ELECTRICIDAD", "DESDE", "HASTA", "carga_agregada", "corregir_cambio_hora",
           "curvas_electricidad"]

# serie agregada, derivada del crudo (sólo acelera la lectura)
CACHE_ELECTRICIDAD = RAIZ / "data" / "processed" / "electricidad_activos_15min.npz"
DESDE, HASTA = "2012-01-01", "2014-12-31"
_CUARTO = pd.Timedelta("15min")


def _agregar(crudo: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    inicio = crudo.index - _CUARTO
    V = crudo.to_numpy()
    nz = V > 0
    prim = inicio[np.argmax(nz, axis=0)]
    ult = inicio[len(inicio) - 1 - np.argmax(nz[::-1], axis=0)]
    activos = nz.any(axis=0) & (prim < pd.Timestamp(DESDE)) & (ult >= pd.Timestamp(HASTA))
    s = pd.Series(np.nansum(V[:, activos], axis=1), index=inicio, name="carga")
    return s[DESDE:HASTA], [str(c) for c in crudo.columns[activos]]


def carga_agregada(ruta=RUTA_ELECTRICIDAD, cache=CACHE_ELECTRICIDAD) -> pd.Series:
    """Carga agregada (kW) cada 15 min, DESDE..HASTA, indexada por el inicio del cuarto.

    Sin corregir el cambio de hora. `attrs["clientes"]` lista los clientes sumados.
    `cache=None` no lee ni escribe la serie agregada.
    """
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        s = pd.Series(z["carga"], index=pd.DatetimeIndex(z["t"]), name="carga")
        clientes = [str(c) for c in z["clientes"]]
    else:
        s, clientes = _agregar(leer_electricidad(ruta))
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, t=s.index.to_numpy(), carga=s.to_numpy(),
                                clientes=np.array(clientes))
    s.attrs["clientes"] = clientes
    return s


def corregir_cambio_hora(serie: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """(serie corregida, cambios). Un día con exactamente cuatro cuartos bajo el 5 % de su
    mediana es un hueco (marzo): se interpola. Un día de octubre con cuatro de sus doce
    primeros cuartos sobre 1,7 veces la mediana de esos doce suma dos horas: se divide."""
    s = serie.astype(float).copy()
    cambios = []
    for dia, g in s.groupby(s.index.normalize()):
        v = g.to_numpy()
        bajos = np.flatnonzero(v < 0.05 * np.median(v))
        altos = np.flatnonzero(v[:12] > 1.7 * np.median(v[:12]))
        if bajos.size == 4:
            s.loc[g.index[bajos]] = np.nan
            cambios.append((dia, "hueco", g.index[bajos[0]].time()))
        elif altos.size == 4 and dia.month == 10:
            s.loc[g.index[altos]] /= 2
            cambios.append((dia, "doble", g.index[altos[0]].time()))
    return s, pd.DataFrame(cambios, columns=["dia", "tipo", "desde"])


def curvas_electricidad(serie: pd.Series | None = None, frecuencia: str = "1h",
                        log: bool = True):
    """(X, unidades, tau, incompleto), con X de forma (n_dias, G) en MW (log MW si `log`)."""
    serie = carga_agregada() if serie is None else serie
    q = pd.Timedelta(frecuencia) / _CUARTO
    if q < 1 or q != int(q) or 96 % int(q):
        raise ValueError(f"frecuencia={frecuencia} no parte el día en cuartos de hora enteros.")
    q = int(q)
    dias = pd.DatetimeIndex(serie.index.normalize().unique())
    idx = pd.date_range(dias[0], periods=dias.size * 96, freq=_CUARTO)
    s, _ = corregir_cambio_hora(serie.reindex(idx))
    falta = s.isna()
    s = s.interpolate(limit_direction="both")
    X = s.to_numpy().reshape(dias.size, 96 // q, q).mean(axis=2) / 1e3
    if log:
        X = np.log(X)
    incompleto = falta.groupby(s.index.normalize()).any().reindex(dias).to_numpy(bool)
    G = 96 // q
    return X, dias, np.arange(1, G + 1) / G, incompleto
