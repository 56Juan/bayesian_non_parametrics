"""Descarga de los datos a data/raw. Se corre una vez, fuera de los notebooks de modelos."""

from .binance import descargar_velas
from .coordinador import descargar_demanda_chile
from .quotsoft import descargar_beijing_quotsoft
from .uci import descargar_beijing, descargar_uci

__all__ = ["descargar_velas", "descargar_demanda_chile", "descargar_beijing", "descargar_beijing_quotsoft",
           "descargar_uci"]
