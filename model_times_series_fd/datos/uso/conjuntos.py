"""Los conjuntos de curvas diarias con su partición por defecto.

`cargar_conjunto(nombre)` devuelve un `Conjunto`: curvas X (T, G), días, grilla, días
incompletos y `corte`, el primer día de prueba. Lo que se estima (base, K, media, FPCA,
Psi, hiperparámetros) sale sólo de las filas anteriores a `corte`.

* "btc": BTCUSDT 5 min, una curva por día UTC; por defecto `log_vol` a 1 h (G = 24), la
  única curva con estructura predecible en los experimentos 00_exp_btc. Los intervalos
  sin velas, que `log_vol` deja en el piso 0.5 log(1e-12), se interpolan en tau.
* "beijing": log PM2.5 horario, promedio de las 12 estaciones (G = 24).
* "electricidad": log MW de los 159 clientes activos 2012-2014 (G = 24).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ...utils.quadrature import pesos_normalizados
from ..rutas import CACHE_ELECTRICIDAD, RUTA_BEIJING, RUTA_BTC, RUTA_ELECTRICIDAD
from .beijing import curvas_beijing, leer_beijing
from .binance import curvas_por_unidad, leer_velas
from .electricidad import curvas_electricidad, leer_electricidad

__all__ = ["CONJUNTOS", "Conjunto", "cargar_conjunto", "particion", "revisar_curvas", "atipicos"]

CONJUNTOS = {
    "btc": {"corte": "2025-01-01", "curva": "log_vol", "frecuencia": "1h"},
    "beijing": {"corte": "2016-03-01", "variable": "PM2.5", "log": True},
    "electricidad": {"corte": "2014-01-01", "frecuencia": "1h", "log": True},
}
_PISO_LOG_VOL = 0.5 * np.log(1e-12)


@dataclass
class Conjunto:
    nombre: str
    X: np.ndarray
    unidades: pd.DatetimeIndex
    tau: np.ndarray
    incompleto: np.ndarray
    corte: pd.Timestamp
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
    """Filas anteriores a `corte` (entrenamiento); error si alguna de las dos partes queda vacía."""
    u = pd.DatetimeIndex(unidades)
    i = int(np.sum(u < pd.Timestamp(corte)))
    if not 0 < i < u.size:
        raise ValueError(f"corte={corte} deja vacío el entrenamiento o la prueba.")
    return i


def _interpolar_en_tau(X, malos):
    X = X.copy()
    for i in np.flatnonzero(malos.any(axis=1)):
        ok = ~malos[i]
        if not ok.any():
            raise ValueError(f"La fila {i} no tiene ningún valor válido.")
        X[i, ~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), X[i, ok])
    return X


def cargar_conjunto(nombre: str, corte=None, **opciones) -> Conjunto:
    """Curvas del conjunto `nombre` con sus opciones por defecto (`CONJUNTOS`), que
    `opciones` reemplaza; `ruta` (y `cache` en electricidad) cambian los archivos."""
    if nombre not in CONJUNTOS:
        raise ValueError(f"nombre debe ser uno de {list(CONJUNTOS)}; recibido {nombre!r}.")
    op = {**CONJUNTOS[nombre], **opciones}
    corte = pd.Timestamp(op.pop("corte") if corte is None else corte)
    op.pop("corte", None)
    if nombre == "btc":
        velas = leer_velas(op.pop("ruta", RUTA_BTC))
        X, u, tau, inc = curvas_por_unidad(velas, "1D", op["frecuencia"], op["curva"])
        if op["curva"] == "log_vol":
            malos = X <= _PISO_LOG_VOL + 1e-9
            X, inc = _interpolar_en_tau(X, malos), inc | malos.any(axis=1)
        u = u.tz_localize(None)
        desc = f"BTCUSDT, {op['curva']}, {op['frecuencia']} (día UTC)"
    elif nombre == "beijing":
        d = leer_beijing(op.pop("ruta", RUTA_BEIJING), op["variable"])
        X, u, tau, inc = curvas_beijing(d, op.get("estaciones"), op["log"], op.get("piso", 1.0))
        desc = f"Beijing, {'log ' if op['log'] else ''}{op['variable']} promedio de estaciones"
    else:
        s = leer_electricidad(op.pop("ruta", RUTA_ELECTRICIDAD), op.pop("cache", CACHE_ELECTRICIDAD))
        X, u, tau, inc = curvas_electricidad(s, op["frecuencia"], op["log"])
        desc = (f"Electricidad, {'log ' if op['log'] else ''}MW de {len(s.attrs['clientes'])} "
                f"clientes, {op['frecuencia']}")
    return Conjunto(nombre, X, pd.DatetimeIndex(u), np.asarray(tau, float),
                    np.asarray(inc, bool), corte, desc, op)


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


def atipicos(X, unidades, tau, umbral: float = 4.0, semanas: int = 4) -> pd.DataFrame:
    """Días cuyo nivel ∫X_t se aleja del de su mismo día de la semana (mediana de +-`semanas`
    semanas) más de `umbral` desviaciones robustas: feriados, cortes, errores de registro."""
    nivel = pd.Series(np.asarray(X, float) @ pesos_normalizados(tau), index=pd.DatetimeIndex(unidades))
    vecinos = [nivel.shift(7 * k, freq="D").reindex(nivel.index)
               for k in range(-semanas, semanas + 1) if k]
    r = nivel - pd.concat(vecinos, axis=1).median(axis=1)
    z = (r - r.median()) / (1.4826 * (r - r.median()).abs().median())
    z = z[z.abs() > umbral].sort_index()
    return pd.DataFrame({"dia": z.index, "z": z.to_numpy(), "dia_semana": z.index.day_name()})
