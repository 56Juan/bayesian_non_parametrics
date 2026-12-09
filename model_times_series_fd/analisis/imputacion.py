"""Imputación de faltantes en una serie cruda fecha × columnas con grilla regular."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .descriptivo import _corridas, _esperadas

__all__ = ["fraccion_faltante", "imputar_pchip", "imputar_vecinos"]


def fraccion_faltante(df: pd.DataFrame) -> pd.DataFrame:
    """Fracción de NA de cada día y columna (sobre G, los puntos de un día completo)."""
    D = df.select_dtypes("number")
    return D.isna().resample("D").sum() / _esperadas(df)


def imputar_pchip(df: pd.DataFrame, umbral: float = 0.75, log: bool = False,
                  columnas=None) -> pd.DataFrame:
    """PCHIP (cúbica monótona por tramos) sobre la serie continua, en los tramos de NA cuyos días
    tienen todos fracción de NA ≤ `umbral`; usa los datos del día vecino en los bordes. Con
    `log`, interpola log(x). El resto de los NA queda NA."""
    D = df.copy()
    cols = list(columnas) if columnas is not None else list(D.select_dtypes("number").columns)
    frac = fraccion_faltante(D[cols])
    dia = D.index.normalize()
    x = np.arange(len(D), dtype=float)
    for c in cols:
        y = D[c].to_numpy(dtype=float)
        if log:
            y = np.log(y)
        falta = np.isnan(y)
        bueno = frac[c].reindex(dia).to_numpy() <= umbral
        apto = np.zeros(len(y), bool)
        for a, n in zip(*_corridas(falta)):
            if bueno[a:a + n].all():
                apto[a:a + n] = True
        obs = ~falta
        apto &= (x > x[obs][0]) & (x < x[obs][-1])
        if apto.any():
            v = PchipInterpolator(x[obs], y[obs])(x[apto])
            D.loc[D.index[apto], c] = np.exp(v) if log else v
    return D


def _por_dia(serie: pd.Series, G: int) -> np.ndarray:
    """Matriz días × G de una columna con grilla regular de días completos."""
    if len(serie) % G:
        raise ValueError("La grilla no tiene días completos de G puntos.")
    return serie.to_numpy(dtype=float).reshape(-1, G)


def imputar_vecinos(df: pd.DataFrame, umbral: float = 0.75, paso: int = 1, log: bool = False,
                    columnas=None) -> pd.DataFrame:
    """Días con fracción de NA > `umbral`: media del día completo más cercano antes y después
    (saltando de a `paso` días) más una constante que la hace calzar con las horas observadas
    del día (cero si está vacío). Sólo rellena NA; con `log`, trabaja sobre log(x)."""
    D = df.copy()
    cols = list(columnas) if columnas is not None else list(D.select_dtypes("number").columns)
    G = _esperadas(D)
    for c in cols:
        Z = _por_dia(D[c], G)
        if log:
            Z = np.log(Z)
        falta = np.isnan(Z)
        completo = ~falta.any(axis=1)
        nuevo = Z.copy()
        for i in np.flatnonzero(falta.mean(axis=1) > umbral):
            vec = []
            for s in (-paso, paso):
                j = i + s
                while 0 <= j < len(Z) and not completo[j]:
                    j += s
                if 0 <= j < len(Z):
                    vec.append(Z[j])
            if not vec:
                continue
            m, obs = np.mean(vec, axis=0), ~falta[i]
            nivel = np.mean(Z[i, obs] - m[obs]) if obs.any() else 0.0
            nuevo[i, falta[i]] = m[falta[i]] + nivel
        D[c] = (np.exp(nuevo) if log else nuevo).ravel()
    return D
