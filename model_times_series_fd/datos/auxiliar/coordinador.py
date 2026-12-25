"""Descarga de la demanda real del Sistema Eléctrico Nacional de Chile desde la API pública SIP
del Coordinador Eléctrico Nacional (recurso `demanda_sistema_real`: `fecha`, `hora` 1..24 en hora
local, `demanda` en MWh). La API entrega un día por consulta y pide la clave `user_key` del plan
"Información Pública (SIP)" (portal.api.coordinador.cl), que se lee de la variable de entorno o
del `.env` de la raíz, fuera de git. Se guarda un CSV por mes, tal como llega.

Funciones
---------
- `clave_coordinador(...)`: lee la `user_key` de la API del Coordinador.
- `descargar_demanda_chile(...)`: descarga la demanda real del SEN, un CSV por mes.
"""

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
    """Lee la `user_key` de la API del Coordinador.

    Busca primero en la variable de entorno y, si no está, en el archivo `.env`.

    Parámetros
    ----------
    variable : str, por defecto 'KEY'
        Nombre de la variable.
    env : str o Path, por defecto RAIZ / '.env'
        Archivo con líneas `NOMBRE=valor`.

    Devuelve
    --------
    str
        La clave, sin comillas ni espacios.

    Restricciones
    -------------
    - KeyError si no está en ninguno de los dos lugares.
    - Es una credencial: no se imprime ni se guarda en el repositorio.
    """
    if os.environ.get(variable):
        return os.environ[variable]
    if Path(env).is_file():
        for linea in Path(env).read_text(encoding="utf-8-sig").splitlines():
            nombre, _, valor = linea.partition("=")
            if nombre.strip() == variable and valor.strip():
                return valor.strip().strip("'\"")
    raise KeyError(f"No hay '{variable}' en el entorno ni en {env}.")


def _dia(fecha: str, clave: str, reintentos: int = 5) -> list[dict]:
    """Filas de demanda de un día, desde la API.

    Reintenta ante 429, errores 5xx y fallas de red, con espera creciente (5, 10, 20 s, ...).

    Parámetros
    ----------
    fecha : str
        Día, "AAAA-MM-DD".
    clave : str
        `user_key` de la API.
    reintentos : int, por defecto 5
        Número máximo de intentos.

    Devuelve
    --------
    list[dict]
        Registros con fecha, hora y demanda; vacía si la API no tiene el día.

    Restricciones
    -------------
    - RuntimeError ante otro código HTTP o al agotar los intentos, con un mensaje que no incluye la
      clave; una falla de red se propaga como URLError.
    - `reintentos` >= 1. Pide a lo más 100 filas, suficientes para un día de 25 horas.
    """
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
    """Descarga la demanda real del SEN, un CSV por mes.

    Guarda `demanda_real_AAAAMM.csv` (fecha, hora, demanda) en `destino`. Sólo pide los días que
    aún no están en el archivo del mes, salvo con `rehacer`.

    Parámetros
    ----------
    desde : str o fecha, por defecto '1999-01-01'
        Primer día a descargar, inclusive.
    hasta : str, fecha o None, por defecto None
        Último día a descargar, inclusive; None es ayer.
    destino : str o Path, por defecto RAW_DEMANDA_CHILE
        Carpeta de salida; se crea si no existe.
    hilos : int, por defecto 4
        Consultas simultáneas.
    variable : str, por defecto 'KEY'
        Variable con la clave (ver `clave_coordinador`).
    rehacer : bool, por defecto False
        True vuelve a pedir todos los días y reemplaza los archivos.

    Devuelve
    --------
    list[str]
        Días sin datos en la fuente (la API publica cada mes con desfase).

    Restricciones
    -------------
    - Requiere internet y la `user_key` (KeyError si falta).
    - Con `rehacer`, el archivo de un mes pedido en parte queda sólo con los días del rango.
    - Los datos se guardan tal como llegan, sin validar horas ni valores.
    """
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
