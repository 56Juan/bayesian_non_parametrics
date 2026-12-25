"""Descarga de velas spot de Binance desde data.binance.vision (público, sin API key).

Meses cerrados: archivo mensual; meses aún no publicados como mensual: archivos diarios.
Cada zip se verifica con su SHA-256 y queda en `RAW_BTC/<par>/<intervalo>/zip`. Desde 2025
los tiempos de spot vienen en microsegundos (se detecta por magnitud). Tiempos en UTC.

Funciones
---------
- `descargar_velas(...)`: descarga las velas spot de un par y las guarda en un solo CSV.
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
    """Descarga el contenido de una URL.

    Parámetros
    ----------
    url : str
        Dirección completa.

    Devuelve
    --------
    bytes
        Cuerpo de la respuesta.

    Restricciones
    -------------
    - Espera máxima de 60 s; los errores HTTP y de red se propagan. No reintenta.
    """
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def _obtener_zip(par, intervalo, frecuencia, etiqueta, cache: Path) -> bytes | None:
    """Zip de velas verificado con su SHA-256, desde el caché o la fuente.

    Parámetros
    ----------
    par : str
        Par de Binance, p. ej. "BTCUSDT".
    intervalo : str
        Intervalo de las velas, p. ej. "5m".
    frecuencia : {"monthly", "daily"}
        Tipo de archivo de la fuente.
    etiqueta : str
        Período del archivo: "AAAA-MM" o "AAAA-MM-DD".
    cache : Path
        Carpeta donde quedan los zips.

    Devuelve
    --------
    bytes o None
        Contenido del zip; None si la fuente no lo tiene (404).

    Restricciones
    -------------
    - ValueError si el SHA-256 no coincide; otros errores HTTP se propagan.
    - Un zip que ya está en el caché se usa sin volver a verificarlo.
    """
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
    """Lee el CSV de velas que trae un zip de Binance.

    Parámetros
    ----------
    datos : bytes
        Contenido del zip.

    Devuelve
    --------
    pd.DataFrame
        Velas con `open_time` y `close_time` en UTC, sin la columna `ignore`.

    Restricciones
    -------------
    - El primer archivo del zip debe tener las 12 columnas de `COLUMNAS`, con o sin encabezado.
    - Milisegundos o microsegundos se distinguen por la magnitud de la primera fila.
    """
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
    """Descarga las velas spot de un par y las guarda en un solo CSV.

    Usa el archivo mensual y, si aún no está publicado, los diarios. Los días sin archivo se
    informan por pantalla.

    Parámetros
    ----------
    par : str, por defecto 'BTCUSDT'
        Par de Binance.
    intervalo : str, por defecto '5m'
        Intervalo de las velas.
    inicio : str, por defecto '2020-01-01'
        Primer día, UTC, inclusive.
    fin : str, por defecto '2026-08-31'
        Último día, UTC, inclusive.
    destino : str o Path, por defecto RAW_BTC
        Carpeta de salida y del caché de zips.

    Devuelve
    --------
    Path
        Ruta del CSV `<par>_<intervalo>_<inicio>_<fin>.csv`.

    Restricciones
    -------------
    - `inicio` <= `fin` (ValueError); RuntimeError si no se descargó nada.
    - Requiere conexión a internet; sobrescribe el CSV si ya existe.
    - No completa el calendario: las velas faltantes no aparecen (lo hace `leer_velas`).
    """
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
