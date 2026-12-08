"""Lectura de las series crudas desde data/raw (`datos.rutas`): fecha × dato, NA donde falta."""

from .beijing import leer_beijing
from .binance import leer_velas
from .coordinador import leer_demanda_chile
from .quotsoft import leer_beijing_quotsoft

__all__ = ["leer_beijing", "leer_beijing_quotsoft", "leer_demanda_chile", "leer_velas"]
