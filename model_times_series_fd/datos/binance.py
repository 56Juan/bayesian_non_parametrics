"""Curvas por unidad (dia u hora, UTC) a partir de velas de 5 min de Binance.

Convencion: la unidad funcional (p. ej. un dia) se parte en G intervalos de
`frecuencia`; tau_g = g / G, g = 1..G, es el cierre del intervalo g y el valor es el
`close` de la ultima vela del intervalo. Cada fila usa solo velas de su propia unidad.
Los huecos se rellenan con el ultimo precio (causal) y se marcan en `incompleto`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["RUTA_BTC", "ACTIVIDAD", "leer_velas", "curvas_por_unidad", "curvas_diarias"]

# curvas de actividad: suma de la columna en cada intervalo (huecos = 0)
ACTIVIDAD = {"volumen": "volume", "volumen_usd": "quote_volume", "n_trades": "n_trades"}

RUTA_BTC = (Path(__file__).resolve().parents[2] / "data" / "raw" / "cripto_binance"
            / "BTCUSDT_5m_20200101_20260831.csv")


def leer_velas(ruta=RUTA_BTC) -> pd.DataFrame:
    d = pd.read_csv(ruta, usecols=["open_time", "open", "close", *ACTIVIDAD.values()])
    d.index = pd.to_datetime(d.pop("open_time"), utc=True, format="ISO8601")
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        raise ValueError("open_time con duplicados o desordenado.")
    idx = pd.date_range(d.index[0].floor("D"), d.index[-1].floor("D") + pd.Timedelta("1D"),
                        freq="5min", inclusive="left")
    d = d.reindex(idx)
    d["hueco"] = d["close"].isna()
    d["close"] = d["close"].ffill()
    d["open"] = d["open"].fillna(d["close"].shift())
    d[list(ACTIVIDAD.values())] = d[list(ACTIVIDAD.values())].fillna(0.0)
    return d


def curvas_por_unidad(velas: pd.DataFrame, unidad: str = "1D", frecuencia: str = "1h",
                      curva: str = "log_apertura"):
    """(X, unidades, tau, incompleto), con X de forma (n_unidades, G).

    curva = "log_apertura": log(P(tau) / P_apertura de la unidad); empieza cerca de 0.
    curva = "retorno": retorno log por intervalo, log P(tau_g) - log P(tau_{g-1}), con
    P(tau_0) la apertura; es la diferencia de la curva "log_apertura".
    curva = "cambio_apertura": P(tau) - P_apertura en dolares, sin log (conserva la escala).
    curva = "nivel": P(tau) en dolares.
    curva = "volumen" / "volumen_usd" / "n_trades": suma por intervalo (>= 0).
    curva = "log_vol": 0.5 log de la varianza realizada de los retornos de 5 min en
    cada intervalo (piso 1e-12), sin retornos que crucen de una unidad a otra.
    """
    G = pd.Timedelta(unidad) / pd.Timedelta(frecuencia)
    if G < 2 or G != int(G):
        raise ValueError(f"{unidad} no se divide en un entero >= 2 de intervalos de {frecuencia}.")
    G = int(G)
    if curva in ("log_apertura", "retorno"):
        v = np.log(velas["close"].resample(frecuencia, label="left", closed="left").last())
    elif curva in ("cambio_apertura", "nivel"):
        v = velas["close"].resample(frecuencia, label="left", closed="left").last()
    elif curva in ACTIVIDAD:
        v = velas[ACTIVIDAD[curva]].resample(frecuencia, label="left", closed="left").sum()
    elif curva == "log_vol":
        r = np.log(velas["close"]).diff()
        r[velas.index.floor(unidad) != (velas.index - pd.Timedelta("5min")).floor(unidad)] = np.nan
        rv = (r**2).resample(frecuencia, label="left", closed="left").sum(min_count=1)
        v = 0.5 * np.log(np.maximum(rv, 1e-12))
    else:
        raise ValueError("curva debe ser 'log_apertura', 'retorno', 'cambio_apertura', 'nivel', 'log_vol' o una de ACTIVIDAD.")
    unidades = v.index.floor(unidad)
    g = ((v.index - unidades) / pd.Timedelta(frecuencia)).astype(int)
    X = pd.DataFrame({"v": v.to_numpy(), "u": unidades, "g": g}).pivot(index="u", columns="g", values="v")
    if curva in ("log_apertura", "retorno"):
        apertura = np.log(velas["open"].resample(unidad).first()).reindex(X.index)
        X = X.sub(apertura, axis=0)
    elif curva == "cambio_apertura":
        X = X.sub(velas["open"].resample(unidad).first().reindex(X.index), axis=0)
    if curva == "retorno":                     # log P(tau_g) - log P(tau_{g-1}); el primero contra la apertura
        X = pd.DataFrame(np.diff(X.to_numpy(), axis=1, prepend=0.0), index=X.index)
    incompleto = velas["hueco"].groupby(velas.index.floor(unidad)).any().reindex(X.index)
    tau = np.arange(1, G + 1) / G
    return X.to_numpy(float), X.index, tau, incompleto.to_numpy(bool)


def curvas_diarias(velas: pd.DataFrame, frecuencia: str = "1h", curva: str = "log_apertura"):
    return curvas_por_unidad(velas, "1D", frecuencia, curva)
