"""Descarga de los archivos diarios de calidad del aire de Beijing de quotsoft.net (datos del
Centro de Monitoreo Ambiental de Beijing, desde 2013-12-06): `beijing_all_AAAAMMDD.csv`,
PM2.5/PM10/AQI horarios, una columna por estación. Algunos días no existen en la fuente."""

from __future__ import annotations

import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..rutas import RAW_BEIJING_QUOTSOFT

__all__ = ["URL_QUOTSOFT", "descargar_beijing_quotsoft"]

URL_QUOTSOFT = "https://quotsoft.net/air/data/beijing_all_{dia}.csv"


def _bajar(dia: str, destino: Path, reintentos: int = 3) -> str | None:
    """Baja un día; devuelve el día si la fuente no lo tiene (404)."""
    archivo = destino / f"beijing_all_{dia}.csv"
    if archivo.exists():
        return None
    for i in range(reintentos):
        try:
            with urllib.request.urlopen(URL_QUOTSOFT.format(dia=dia), timeout=60) as r:
                contenido = r.read()
            if not contenido.startswith(b"date,"):  # a veces responde 200 con HTML o vacío
                return dia
            archivo.write_bytes(contenido)
            return None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return dia
            if i == reintentos - 1:
                raise
        except urllib.error.URLError:
            if i == reintentos - 1:
                raise


def descargar_beijing_quotsoft(desde="2013-12-06", hasta=None, destino=RAW_BEIJING_QUOTSOFT,
                               hilos: int = 8) -> list[str]:
    """Baja los días `desde`..`hasta` (por defecto, ayer) a `destino`, saltando los ya bajados.
    Devuelve los días que la fuente no tiene (404, vacíos o sin CSV)."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    hasta = hasta or (pd.Timestamp.today().normalize() - pd.Timedelta("1D"))
    dias = pd.date_range(desde, hasta, freq="D").strftime("%Y%m%d")
    with ThreadPoolExecutor(hilos) as ex:
        faltan = [d for d in ex.map(lambda d: _bajar(d, destino), dias) if d]
    return sorted(faltan)
