"""Descarga de los datos a data/raw. Se corre una vez, fuera de los notebooks de modelos."""

from .binance import descargar_velas
from .uci import descargar_beijing, descargar_electricidad, descargar_uci

__all__ = ["descargar_velas", "descargar_beijing", "descargar_electricidad", "descargar_uci"]
