"""Conjuntos de curvas diarias que exporta `00_tratamiento_datos` a data/processed, con su
partición. Lo que se estima (base, K, media, FPCA, Psi, hiperparámetros) sale sólo de las filas
anteriores al corte.

Convención: un día tiene G puntos; tau_g = g / G, g = 1..G, y el valor g es el de la hora
(o vela) g - 1 del día.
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
        return self.tau.size

    @property
    def i_ini(self) -> int:
        """Número de días de entrenamiento: la prueba son las filas i_ini..T-1."""
        return particion(self.unidades, self.corte)

    def revisar(self) -> pd.Series:
        return revisar_curvas(self.X, self.unidades, self.incompleto, self.i_ini)


def particion(unidades, corte) -> int:
    """Filas de entrenamiento: las anteriores a la fecha `corte`, o la fracción `corte` en (0, 1)
    de los días. Error si alguna de las dos partes queda vacía."""
    u = pd.DatetimeIndex(unidades)
    if isinstance(corte, float):
        i = int(round(corte * u.size))
    else:
        i = int(np.sum(u < pd.Timestamp(corte)))
    if not 0 < i < u.size:
        raise ValueError(f"corte={corte} deja vacío el entrenamiento o la prueba.")
    return i


def cargar_conjunto(nombre: str, corte=None, ruta=PROCESADOS) -> Conjunto:
    """Curvas `curvas_<nombre>.csv` (día × G) de `ruta`. `incompleto` marca los días con algún
    punto imputado (`imputados_<nombre>.csv`, si existe)."""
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
    """Huecos de calendario, duplicados, valores no finitos y días incompletos."""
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
