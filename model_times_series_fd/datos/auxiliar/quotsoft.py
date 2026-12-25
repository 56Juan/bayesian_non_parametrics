"""Descarga de los archivos diarios de calidad del aire de Beijing de quotsoft.net (datos del
Centro de Monitoreo Ambiental de Beijing, desde 2013-12-06): `beijing_all_AAAAMMDD.csv`,
PM2.5/PM10/AQI horarios, una columna por estación. Algunos días no existen en la fuente.

Funciones
---------
- `descargar_beijing_quotsoft(...)`: descarga los archivos diarios de calidad del aire de Beijing.
"""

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
    """Descarga el archivo de un día, si no está ya en disco.

    Parámetros
    ----------
    dia : str
        Día, "AAAAMMDD".
    destino : Path
        Carpeta de salida.
    reintentos : int, por defecto 3
        Número máximo de intentos ante fallas de red u HTTP.

    Devuelve
    --------
    str o None
        El día si la fuente no lo tiene (404, vacío o sin CSV); None si quedó en disco.

    Restricciones
    -------------
    - El contenido debe empezar con "date,"; si no, no se guarda.
    - Los errores distintos de 404 se propagan al agotar los intentos.
    """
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
    """Descarga los archivos diarios de calidad del aire de Beijing.

    Parámetros
    ----------
    desde : str o fecha, por defecto '2013-12-06'
        Primer día a descargar, inclusive.
    hasta : str, fecha o None, por defecto None
        Último día a descargar, inclusive; None es ayer.
    destino : str o Path, por defecto RAW_BEIJING_QUOTSOFT
        Carpeta de salida; se crea si no existe.
    hilos : int, por defecto 8
        Descargas simultáneas.

    Devuelve
    --------
    list[str]
        Días "AAAAMMDD" que la fuente no tiene (404, vacíos o sin CSV), ordenados.

    Restricciones
    -------------
    - Requiere conexión a internet; la fuente empieza el 2013-12-06.
    - Los archivos ya bajados se saltan sin revisar su contenido.
    """
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    hasta = hasta or (pd.Timestamp.today().normalize() - pd.Timedelta("1D"))
    dias = pd.date_range(desde, hasta, freq="D").strftime("%Y%m%d")
    with ThreadPoolExecutor(hilos) as ex:
        faltan = [d for d in ex.map(lambda d: _bajar(d, destino), dias) if d]
    return sorted(faltan)
