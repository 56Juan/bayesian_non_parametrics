"""Imputación de faltantes en una serie cruda fecha × columnas con grilla regular.

Funciones
---------
- `fraccion_faltante(df)`: calcula la fracción de NA de cada día y columna.
- `imputar_pchip(df, ...)`: rellena los NA interpolando con PCHIP, en días con pocos faltantes.
- `imputar_vecinos(df, ...)`: rellena los días con demasiados NA a partir de los días vecinos
  completos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .descriptivo import _corridas, _esperadas

__all__ = ["fraccion_faltante", "imputar_pchip", "imputar_vecinos"]


def fraccion_faltante(df: pd.DataFrame) -> pd.DataFrame:
    """Fracción de NA de cada día y columna.

    Decide qué método de imputación recibe cada día.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.

    Devuelve
    --------
    pd.DataFrame
        Día × columna, con la fracción de NA sobre G, los puntos de un día completo.

    Restricciones
    -------------
    - Requiere un `DatetimeIndex`, porque agrupa por día con `resample`.
    - El calendario debe estar completo: las filas ausentes no cuentan como NA.
    """
    D = df.select_dtypes("number")
    return D.isna().resample("D").sum() / _esperadas(df)


def imputar_pchip(df: pd.DataFrame, umbral: float = 0.75, log: bool = False,
                  columnas=None) -> pd.DataFrame:
    """Imputa con PCHIP (cúbica monótona por tramos) sobre la serie continua.

    Rellena los tramos de NA cuyos días tienen todos fracción de NA ≤ `umbral`; usa los datos del
    día vecino en los bordes. El resto de los NA queda NA (ver `imputar_vecinos`).

    Parámetros
    ----------
    df : pd.DataFrame
        Serie en una grilla regular, con `DatetimeIndex` y NaN donde falta el dato.
    umbral : float, por defecto 0.75
        Fracción máxima de NA por día, en [0, 1].
    log : bool, por defecto False
        True interpola log(x) y vuelve a la escala original.
    columnas : iterable de str o None, por defecto None
        Columnas a tratar; None toma todas las numéricas.

    Devuelve
    --------
    pd.DataFrame
        Copia de `df` con los tramos aptos rellenados; los valores observados no cambian.

    Restricciones
    -------------
    - Con `log` los datos deben ser > 0; no se valida.
    - Una columna sin ninguna observación da IndexError.
    - No extrapola: los NA antes del primer dato o después del último quedan NA.
    - Usa valores posteriores al hueco: es un tratamiento de datos, no un pronóstico.
    """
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
    """Matriz días × G de una columna con grilla regular de días completos.

    Parámetros
    ----------
    serie : pd.Series
        Columna en orden temporal.
    G : int
        Puntos por día.

    Devuelve
    --------
    np.ndarray (días, G)
        Los valores de la serie, un día por fila.

    Restricciones
    -------------
    - ValueError si el largo no es múltiplo de G.
    - Supone que la serie parte en la primera hora de un día; no se valida.
    """
    if len(serie) % G:
        raise ValueError("La grilla no tiene días completos de G puntos.")
    return serie.to_numpy(dtype=float).reshape(-1, G)


def imputar_vecinos(df: pd.DataFrame, umbral: float = 0.75, paso: int = 1, log: bool = False,
                    columnas=None) -> pd.DataFrame:
    """Imputa los días con demasiados NA a partir de los días vecinos completos.

    Para los días con fracción de NA > `umbral`: media del día completo más cercano antes y después
    (saltando de a `paso` días) más una constante que la hace calzar con las horas observadas del
    día (cero si está vacío). Sólo rellena NA.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie en una grilla regular de días completos, con NaN donde falta el dato.
    umbral : float, por defecto 0.75
        Fracción de NA sobre la cual se usa este método, en [0, 1].
    paso : int, por defecto 1
        Días entre vecinos candidatos: 1, el contiguo; 7, el mismo día de la semana.
    log : bool, por defecto False
        True trabaja sobre log(x) y vuelve a la escala original.
    columnas : iterable de str o None, por defecto None
        Columnas a tratar; None toma todas las numéricas.

    Devuelve
    --------
    pd.DataFrame
        Copia de `df` con esos días rellenados; los demás NA quedan NA.

    Restricciones
    -------------
    - Todos los días deben tener G puntos (ValueError): aplicar antes `a_reloj_local` si hay cambio
      de hora.
    - `paso` >= 1; no se valida, y con 0 la búsqueda no termina.
    - Con `log` los datos deben ser > 0; no se valida.
    - Si sólo hay vecino completo de un lado, usa ése; si no hay ninguno, el día queda sin imputar.
    """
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
