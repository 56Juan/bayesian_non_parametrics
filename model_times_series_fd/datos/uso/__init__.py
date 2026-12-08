"""Lectura de los datos para los notebooks: siempre desde data/raw (`datos.rutas`)."""

from .beijing import curvas_beijing, leer_beijing
from .binance import ACTIVIDAD, curvas_diarias, curvas_por_unidad, leer_velas
from .conjuntos import CONJUNTOS, Conjunto, atipicos, cargar_conjunto, particion, revisar_curvas
from .electricidad import corregir_cambio_hora, curvas_electricidad, leer_electricidad

__all__ = ["ACTIVIDAD", "CONJUNTOS", "Conjunto", "atipicos", "cargar_conjunto",
           "corregir_cambio_hora", "curvas_beijing", "curvas_diarias", "curvas_electricidad",
           "curvas_por_unidad", "leer_beijing", "leer_electricidad", "leer_velas", "particion",
           "revisar_curvas"]
