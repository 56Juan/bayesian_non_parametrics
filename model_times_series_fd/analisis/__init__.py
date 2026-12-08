"""Análisis sobre las series crudas de `datos`: armado de curvas, limpieza, conjuntos y partición."""

from .beijing import curvas_beijing
from .binance import ACTIVIDAD, curvas_diarias, curvas_por_unidad, preparar_velas
from .conjuntos import CONJUNTOS, Conjunto, cargar_conjunto, particion, revisar_curvas
from .electricidad import (CACHE_ELECTRICIDAD, DESDE, HASTA, carga_agregada, corregir_cambio_hora,
                           curvas_electricidad)

__all__ = ["ACTIVIDAD", "CACHE_ELECTRICIDAD", "CONJUNTOS", "Conjunto", "DESDE", "HASTA",
           "cargar_conjunto", "carga_agregada", "corregir_cambio_hora", "curvas_beijing",
           "curvas_diarias", "curvas_electricidad", "curvas_por_unidad", "particion",
           "preparar_velas", "revisar_curvas"]
