"""Descarga de velas spot de Binance desde data.binance.vision (público, sin API key).

Meses cerrados: archivo mensual; meses aún no publicados como mensual: archivos diarios.
Cada zip se verifica con su SHA-256 y queda en `RAW_BTC/<par>/<intervalo>/zip`. Desde 2025
los tiempos de spot vienen en microsegundos (se detecta por magnitud). Tiempos en UTC.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ..rutas import RAW_BTC

__all__ = ["BASE_BINANCE", "COLUMNAS", "descargar_velas"]

BASE_BINANCE = "https://data.binance.vision/data/spot"
COLUMNAS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _bajar(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def _obtener_zip(par, intervalo, frecuencia, etiqueta, cache: Path) -> bytes | None:
    """Zip verificado, o None si no existe. frecuencia: 'monthly' | 'daily'."""
    nombre = f"{par}-{intervalo}-{etiqueta}.zip"
    ruta = cache / frecuencia / nombre
    if ruta.exists():
        return ruta.read_bytes()
    url = f"{BASE_BINANCE}/{frecuencia}/klines/{par}/{intervalo}/{nombre}"
    try:
        datos = _bajar(url)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    sha = _bajar(url + ".CHECKSUM").decode().split()[0]
    if hashlib.sha256(datos).hexdigest() != sha:
        raise ValueError(f"Checksum no coincide: {nombre}.")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)
    return datos


def _leer_zip(datos: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(datos)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLUMNAS)
    if not str(d.iloc[0, 0]).isdigit():        # algunos archivos traen encabezado
        d = d.iloc[1:].astype({c: float for c in COLUMNAS})
    for c in ("open_time", "close_time"):
        unidad = "us" if d[c].iloc[0] > 1e14 else "ms"
        d[c] = pd.to_datetime(d[c].astype("int64"), unit=unidad, utc=True)
    return d.drop(columns="ignore")


def descargar_velas(par: str = "BTCUSDT", intervalo: str = "5m", inicio: str = "2020-01-01",
                    fin: str = "2026-08-31", destino=RAW_BTC) -> Path:
    """Baja las velas [inicio, fin] (UTC, inclusive) y guarda
    `destino/<par>_<intervalo>_<inicio>_<fin>.csv`. Devuelve la ruta del CSV."""
    ini, fn = pd.Timestamp(inicio, tz="UTC"), pd.Timestamp(fin, tz="UTC")
    if ini > fn:
        raise ValueError("inicio debe ser <= fin.")
    destino = Path(destino)
    cache = destino / par / intervalo / "zip"
    partes, faltantes = [], []
    for mes in pd.period_range(ini.tz_localize(None), fn.tz_localize(None), freq="M"):
        datos = _obtener_zip(par, intervalo, "monthly", mes.strftime("%Y-%m"), cache)
        if datos is not None:
            partes.append(_leer_zip(datos))
            continue
        for dia in pd.date_range(max(mes.start_time, ini.tz_localize(None)),
                                 min(mes.end_time, fn.tz_localize(None)), freq="D"):
            datos = _obtener_zip(par, intervalo, "daily", dia.strftime("%Y-%m-%d"), cache)
            if datos is None:
                faltantes.append(dia.date())
            else:
                partes.append(_leer_zip(datos))
    if not partes:
        raise RuntimeError("No se descargó nada: revisar par, intervalo y fechas.")
    velas = (pd.concat(partes).drop_duplicates("open_time").sort_values("open_time")
             .loc[lambda d: (d["open_time"] >= ini) & (d["open_time"] < fn + pd.Timedelta(days=1))]
             .reset_index(drop=True))
    if faltantes:
        print("Días sin archivo:", faltantes)
    archivo = destino / f"{par}_{intervalo}_{ini:%Y%m%d}_{fn:%Y%m%d}.csv"
    velas.to_csv(archivo, index=False)
    return archivo
