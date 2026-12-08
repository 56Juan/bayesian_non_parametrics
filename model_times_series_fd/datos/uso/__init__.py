"""Lectura de las series crudas desde data/raw (`datos.rutas`): fecha × dato, NA donde falta."""

from .beijing import leer_beijing
from .binance import leer_velas
from .electricidad import leer_electricidad

__all__ = ["leer_beijing", "leer_electricidad", "leer_velas"]
