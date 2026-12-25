"""Conjuntos de curvas diarias que exporta `00_tratamiento_datos` a data/processed, con su
partición. Lo que se estima (base, K, media, FPCA, Psi, hiperparámetros) sale sólo de las filas
anteriores al corte.

Convención: un día tiene G puntos; tau_g = g / G, g = 1..G, y el valor g es el de la hora
(o vela) g - 1 del día.

Funciones
---------
- `particion(unidades, corte)`: calcula cuántas filas son de entrenamiento según una fecha o una
  fracción.
- `cargar_conjunto(nombre, ...)`: lee las curvas procesadas de una serie y arma su `Conjunto`.
- `revisar_curvas(X, unidades, ...)`: informa huecos de calendario, duplicados, valores no finitos
  y días incompletos.

Clases
------
- `Conjunto`: curvas diarias de una serie, con su grilla y su partición.
    - `G`: número de puntos por curva.
    - `i_ini`: número de días de entrenamiento; la prueba son las filas siguientes.
    - `revisar()`: aplica `revisar_curvas` al conjunto.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..datos.rutas import RAIZ

__all__ = ["CONJUNTOS", "PROCESADOS", "Conjunto", "cargar_conjunto", "particion",
           "revisar_curvas"]

PROCESADOS = RAIZ / "data" / "processed"

# corte: fecha del primer día de prueba o fracción de días de entrenamiento (provisional)
CONJUNTOS = {
    "btc": {"corte": 0.8},
    "beijing": {"corte": 0.8},
    "electricidad": {"corte": 0.8},
}
DESCRIPCION = {
    "btc": "BTCUSDT, log del volumen de 5 min (día UTC, G = 288)",
    "beijing": "Beijing, estación Wanliu, PM2.5 horario (G = 24)",
    "electricidad": "Chile, demanda real horaria del SEN, MWh (hora local, G = 24)",
}


@dataclass
class Conjunto:
    """Conjunto de curvas diarias con su grilla y su partición.

    Es lo que devuelve `cargar_conjunto` y lo que consumen los notebooks y las etapas.

    Parámetros
    ----------
    nombre : str
        Clave del conjunto en `CONJUNTOS`.
    X : np.ndarray (T, G)
        Curvas, una fila por día.
    unidades : pd.DatetimeIndex (T,)
        Fecha de cada curva.
    tau : np.ndarray (G,)
        Grilla en (0, 1], tau_g = g / G.
    incompleto : np.ndarray de bool (T,)
        True en los días con algún punto imputado.
    corte : str, fecha o float
        Primer día de prueba, o fracción de días de entrenamiento.
    descripcion : str
        Fuente, variable y unidades.
    opciones : dict, por defecto dict()
        Opciones con que se cargó.

    Restricciones
    -------------
    - `X`, `unidades` e `incompleto` deben tener el mismo número de filas; no se valida.
    - El corte debe dejar días en las dos partes (ver `particion`).
    """

    nombre: str
    X: np.ndarray
    unidades: pd.DatetimeIndex
    tau: np.ndarray
    incompleto: np.ndarray
    corte: object
    descripcion: str
    opciones: dict = field(default_factory=dict)

    @property
    def G(self) -> int:
        """Número de puntos por curva.

        Devuelve
        --------
        int
            Largo de `tau`.

        Restricciones
        -------------
        - Sólo lectura; debe coincidir con las columnas de `X`.
        """
        return self.tau.size

    @property
    def i_ini(self) -> int:
        """Número de días de entrenamiento: la prueba son las filas i_ini..T-1.

        Devuelve
        --------
        int
            Índice de la primera fila de prueba.

        Restricciones
        -------------
        - ValueError si el corte deja vacía alguna de las dos partes.
        """
        return particion(self.unidades, self.corte)

    def revisar(self) -> pd.Series:
        """Revisión de calendario y calidad del conjunto.

        Devuelve
        --------
        pd.Series
            La de `revisar_curvas`, con la partición incluida.

        Restricciones
        -------------
        - Las de `revisar_curvas` y `particion`.
        """
        return revisar_curvas(self.X, self.unidades, self.incompleto, self.i_ini)


def particion(unidades, corte) -> int:
    """Número de filas de entrenamiento según una fecha o una fracción.

    Parámetros
    ----------
    unidades : array-like de fechas (T,)
        Fecha de cada curva, en orden creciente.
    corte : str, fecha o float
        Fecha del primer día de prueba (entrenan las anteriores), o fracción de los días en (0, 1).

    Devuelve
    --------
    int
        Filas de entrenamiento, entre 1 y T - 1.

    Restricciones
    -------------
    - ValueError si el entrenamiento o la prueba quedan vacíos.
    - Sólo un `float` se lee como fracción; cualquier otro tipo se interpreta como fecha.
    - Supone las fechas ordenadas; no se valida.
    """
    u = pd.DatetimeIndex(unidades)
    if isinstance(corte, float):
        i = int(round(corte * u.size))
    else:
        i = int(np.sum(u < pd.Timestamp(corte)))
    if not 0 < i < u.size:
        raise ValueError(f"corte={corte} deja vacío el entrenamiento o la prueba.")
    return i


def cargar_conjunto(nombre: str, corte=None, ruta=PROCESADOS) -> Conjunto:
    """Lee las curvas procesadas de una serie y arma su `Conjunto`.

    Lee `curvas_<nombre>.csv` (día × G) de `ruta`. `incompleto` marca los días con algún punto
    imputado (`imputados_<nombre>.csv`, si existe).

    Parámetros
    ----------
    nombre : {"btc", "beijing", "electricidad"}
        Clave de `CONJUNTOS`.
    corte : str, fecha, float o None, por defecto None
        Partición (ver `particion`); None usa la de `CONJUNTOS`.
    ruta : str o Path, por defecto PROCESADOS
        Carpeta de los CSV procesados.

    Devuelve
    --------
    Conjunto
        Curvas, fechas, grilla y partición.

    Restricciones
    -------------
    - ValueError si `nombre` no está en `CONJUNTOS`; FileNotFoundError si falta el CSV de curvas.
    - El CSV debe traer una columna `fecha` y G columnas numéricas en orden de hora.
    - No imputa ni transforma: los NaN del CSV pasan a `X` (`revisar_curvas` los cuenta).
    """
    if nombre not in CONJUNTOS:
        raise ValueError(f"nombre debe ser uno de {list(CONJUNTOS)}; recibido {nombre!r}.")
    ruta = Path(ruta)
    corte = CONJUNTOS[nombre]["corte"] if corte is None else corte
    C = pd.read_csv(ruta / f"curvas_{nombre}.csv", index_col="fecha", parse_dates=True)
    archivo = ruta / f"imputados_{nombre}.csv"
    if archivo.is_file():
        M = pd.read_csv(archivo, index_col="fecha", parse_dates=True).reindex(C.index)
        incompleto = M.fillna(0).to_numpy().astype(bool).any(axis=1)
    else:
        incompleto = np.zeros(len(C), bool)
    G = C.shape[1]
    return Conjunto(nombre, C.to_numpy(float), pd.DatetimeIndex(C.index),
                    np.arange(1, G + 1) / G, incompleto, corte, DESCRIPCION[nombre],
                    {"corte": corte})


def revisar_curvas(X, unidades, incompleto=None, i_ini: int | None = None) -> pd.Series:
    """Huecos de calendario, duplicados, valores no finitos y días incompletos.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas, una fila por día.
    unidades : array-like de fechas (T,)
        Fecha de cada curva.
    incompleto : array-like de bool (T,) o None, por defecto None
        Días con puntos imputados.
    i_ini : int o None, por defecto None
        Primera fila de prueba; agrega los conteos de la partición.

    Devuelve
    --------
    pd.Series
        Un valor por revisión: dias, G, desde, hasta, dias_faltantes, duplicados, ordenado,
        no_finitos y, según los argumentos, incompletos y tamaños de la partición.

    Restricciones
    -------------
    - Supone una curva por día de calendario.
    - Sólo informa: no lanza errores ni corrige los problemas que encuentra.
    """
    u = pd.DatetimeIndex(unidades)
    X = np.asarray(X, dtype=float)
    calendario = pd.date_range(u.min(), u.max(), freq="1D")
    r = {"dias": u.size, "G": X.shape[1], "desde": u.min().date(), "hasta": u.max().date(),
         "dias_faltantes": int(calendario.difference(u).size),
         "duplicados": int(u.duplicated().sum()),
         "ordenado": bool(u.is_monotonic_increasing),
         "no_finitos": int((~np.isfinite(X)).sum())}
    if incompleto is not None:
        inc = np.asarray(incompleto, bool)
        r["incompletos"] = int(inc.sum())
        if i_ini is not None:
            r["incompletos_prueba"] = int(inc[i_ini:].sum())
    if i_ini is not None:
        r.update({"entrenamiento": i_ini, "prueba": u.size - i_ini,
                  "primer_dia_prueba": u[i_ini].date()})
    return pd.Series(r, dtype=object)
