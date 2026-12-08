"""Rutas de los datos. `auxiliar` descarga a RAW; `uso` lee siempre desde RAW."""

from __future__ import annotations

from pathlib import Path

__all__ = ["RAIZ", "RAW", "PROCESSED", "RAW_BTC", "RAW_BEIJING", "RAW_ELECTRICIDAD",
           "RUTA_BTC", "RUTA_BEIJING", "RUTA_ELECTRICIDAD", "CACHE_ELECTRICIDAD"]

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"

# carpetas de cada serie en data/raw
RAW_BTC = RAW / "cripto_binance"
RAW_BEIJING = RAW / "beijing_prsa"
RAW_ELECTRICIDAD = RAW / "uci_electricity"

# archivos que leen los módulos de `uso`
RUTA_BTC = RAW_BTC / "BTCUSDT_5m_20200101_20260831.csv"
RUTA_BEIJING = RAW_BEIJING
RUTA_ELECTRICIDAD = RAW_ELECTRICIDAD / "LD2011_2014.txt"
# serie agregada de electricidad, derivada de RUTA_ELECTRICIDAD (sólo acelera la lectura)
CACHE_ELECTRICIDAD = PROCESSED / "electricidad_activos_15min.npz"
