"""Descarga de conjuntos del UCI Machine Learning Repository a data/raw.

* Beijing (UCI 501): zip que trae otro zip con los 12 PRSA_Data_*.csv; se dejan planos en
  `RAW_BEIJING`.
* Electricidad (UCI 321): zip con LD2011_2014.txt (~710 MB descomprimido) en
  `RAW_ELECTRICIDAD`.
"""

from __future__ import annotations

import fnmatch
import io
import urllib.request
import zipfile
from pathlib import Path

from ..rutas import RAW_BEIJING, RAW_ELECTRICIDAD

__all__ = ["URL_BEIJING", "URL_ELECTRICIDAD", "descargar_uci", "descargar_beijing",
           "descargar_electricidad"]

URL_BEIJING = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
URL_ELECTRICIDAD = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"


def _extraer(datos: bytes, destino: Path, patron: str) -> list[Path]:
    """Extrae, sin subcarpetas, los archivos que calzan con `patron`; entra a zips anidados."""
    hechos = []
    with zipfile.ZipFile(io.BytesIO(datos)) as z:
        for nombre in z.namelist():
            base = Path(nombre).name
            if nombre.startswith("__MACOSX") or not base:
                continue
            if base.lower().endswith(".zip"):
                hechos += _extraer(z.read(nombre), destino, patron)
            elif fnmatch.fnmatch(base, patron):
                (destino / base).write_bytes(z.read(nombre))
                hechos.append(destino / base)
    return hechos


def descargar_uci(url: str, destino, patron: str = "*", guardar_zip: bool = True) -> list[Path]:
    """Baja el zip de `url`, lo guarda en `destino` (si `guardar_zip`) y extrae los
    archivos que calzan con `patron`. Devuelve las rutas extraídas."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    zip_local = destino / Path(url).name.replace("+", "_")
    if zip_local.exists():
        datos = zip_local.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=300) as r:
            datos = r.read()
        if guardar_zip:
            zip_local.write_bytes(datos)
    hechos = _extraer(datos, destino, patron)
    if not hechos:
        raise RuntimeError(f"El zip de {url} no trae archivos '{patron}'.")
    return hechos


def descargar_beijing(destino=RAW_BEIJING) -> list[Path]:
    return descargar_uci(URL_BEIJING, destino, "PRSA_Data_*.csv", guardar_zip=False)


def descargar_electricidad(destino=RAW_ELECTRICIDAD) -> list[Path]:
    return descargar_uci(URL_ELECTRICIDAD, destino, "LD2011_2014.txt")
