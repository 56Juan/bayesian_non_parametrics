"""Datos: `auxiliar` descarga a data/raw; `uso` lee desde data/raw. Se reexporta `uso`."""

from .rutas import CACHE_ELECTRICIDAD, RAW, RUTA_BEIJING, RUTA_BTC, RUTA_ELECTRICIDAD
from .uso import *  # noqa: F401,F403
from .uso import __all__ as _uso

__all__ = ["RAW", "RUTA_BTC", "RUTA_BEIJING", "RUTA_ELECTRICIDAD", "CACHE_ELECTRICIDAD", *_uso]
