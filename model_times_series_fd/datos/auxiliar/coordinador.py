"""Descarga de la demanda real del Sistema Eléctrico Nacional de Chile desde la API pública SIP
del Coordinador Eléctrico Nacional (recurso `demanda_sistema_real`: `fecha`, `hora` 1..24 en hora
local, `demanda` en MWh). La API entrega un día por consulta y pide la clave `user_key` del plan
"Información Pública (SIP)" (portal.api.coordinador.cl), que se lee de la variable de entorno o
del `.env` de la raíz, fuera de git. Se guarda un CSV por mes, tal como llega."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..rutas import RAIZ, RAW_DEMANDA_CHILE

__all__ = ["URL_DEMANDA_REAL", "clave_coordinador", "descargar_demanda_chile"]

URL_DEMANDA_REAL = "https://sipub.api.coordinador.cl/api/v2/recursos/demanda_sistema_real/"


def clave_coordinador(variable: str = "KEY", env=RAIZ / ".env") -> str:
    """La `user_key` desde la variable de entorno `variable` o, si no está, desde `env`."""
    if os.environ.get(variable):
        return os.environ[variable]
    if Path(env).is_file():
        for linea in Path(env).read_text(encoding="utf-8-sig").splitlines():
            nombre, _, valor = linea.partition("=")
            if nombre.strip() == variable and valor.strip():
                return valor.strip().strip("'\"")
    raise KeyError(f"No hay '{variable}' en el entorno ni en {env}.")


def _dia(fecha: str, clave: str, reintentos: int = 5) -> list[dict]:
    """Las filas de un día (vacío si la API no lo tiene). Reintenta ante 429 y 5xx."""
    url = URL_DEMANDA_REAL + "?" + urllib.parse.urlencode(
        {"user_key": clave, "fecha": fecha, "limit": 100})
    for i in range(reintentos):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)["results"]
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < reintentos - 1:
                time.sleep(2 ** i * 5)
                continue
            raise RuntimeError(f"La API respondió {e.code} para {fecha}.") from None
        except urllib.error.URLError:
            if i == reintentos - 1:
                raise
            time.sleep(2 ** i * 5)


def descargar_demanda_chile(desde="1999-01-01", hasta=None, destino=RAW_DEMANDA_CHILE,
                            hilos: int = 4, variable: str = "KEY",
                            rehacer: bool = False) -> list[str]:
    """Baja los días `desde`..`hasta` (por defecto, ayer) a `destino`, un archivo
    `demanda_real_AAAAMM.csv` (fecha, hora, demanda) por mes. Sólo pide los días que aún no están
    en el archivo del mes, salvo `rehacer`. Devuelve los días sin datos en la fuente (la API
    publica cada mes con desfase)."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    clave = clave_coordinador(variable)
    hasta = hasta or (pd.Timestamp.today().normalize() - pd.Timedelta("1D"))
    dias = pd.date_range(desde, hasta, freq="D")
    sin_datos = []
    with ThreadPoolExecutor(hilos) as ex:
        for mes, grupo in dias.to_series().groupby(dias.to_period("M")):
            archivo = destino / f"demanda_real_{mes.strftime('%Y%m')}.csv"
            fechas = grupo.dt.strftime("%Y-%m-%d").tolist()
            previo = pd.read_csv(archivo) if archivo.exists() else None
            if previo is not None and not rehacer:
                fechas = [f for f in fechas if f not in set(previo["fecha"])]
                if not fechas:
                    continue
            filas = list(ex.map(lambda f: _dia(f, clave), fechas))
            sin_datos += [f for f, r in zip(fechas, filas) if not r]
            nuevo = pd.DataFrame([x for r in filas for x in r], columns=["fecha", "hora", "demanda"])
            if previo is not None and not rehacer:
                nuevo = pd.concat([previo, nuevo])
            if len(nuevo):
                nuevo.sort_values(["fecha", "hora"]).to_csv(archivo, index=False)
    return sin_datos
