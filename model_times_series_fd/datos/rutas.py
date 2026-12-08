"""Rutas de los datos. `auxiliar` descarga a RAW; `uso` lee siempre desde RAW."""

from __future__ import annotations

from pathlib import Path

__all__ = ["RAIZ", "RAW", "RAW_BTC", "RAW_BEIJING", "RAW_BEIJING_QUOTSOFT", "RAW_DEMANDA_CHILE", "RUTA_BTC",
           "RUTA_BEIJING"]

RAIZ = Path(__file__).resolve().parents[2]
RAW = RAIZ / "data" / "raw"

# carpetas de cada serie en data/raw
RAW_BTC = RAW / "cripto_binance"
RAW_BEIJING = RAW / "beijing_prsa"
RAW_BEIJING_QUOTSOFT = RAW / "beijing_quotsoft"
RAW_DEMANDA_CHILE = RAW / "cen_demanda_real"

# archivos que leen los módulos de `uso`
RUTA_BTC = RAW_BTC / "BTCUSDT_5m_20200101_20260831.csv"
RUTA_BEIJING = RAW_BEIJING
