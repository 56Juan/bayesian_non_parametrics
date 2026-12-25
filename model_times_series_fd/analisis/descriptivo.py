"""Descriptivo genérico de una serie cruda: un `DataFrame` fecha × columnas (velas, estaciones,
clientes). Sirve igual para las tres series de `datos`; sólo usa las columnas numéricas.

Funciones
---------
- `huecos(serie)`: ubica los tramos consecutivos de NA de una columna.
- `resumen_faltantes(df)`: resume los faltantes de cada columna.
- `faltantes_por_periodo(df, ...)`: cuenta los NA por período y columna.
- `observaciones_por_dia(df)`: cuenta las observaciones (no NA) por día y columna.
- `resumen_por_dia(df)`: cuenta los días completos, incompletos y vacíos de cada columna.
- `dias_menos_observaciones(df, ...)`: lista los días con menos observaciones, entre los
  incompletos o vacíos.
- `distribucion(df, ...)`: calcula los estadísticos descriptivos de cada columna, sin los NA.
- `resumen_atipicos(df, ...)`: calcula los límites, la cantidad y el porcentaje de atípicos de cada
  columna.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["dias_menos_observaciones", "distribucion", "faltantes_por_periodo", "huecos",
           "observaciones_por_dia", "resumen_atipicos", "resumen_faltantes",
           "resumen_por_dia"]

CUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def _numericas(df: pd.DataFrame) -> pd.DataFrame:
    """Columnas numéricas de la serie.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda.

    Devuelve
    --------
    pd.DataFrame
        Sólo las columnas numéricas, con el mismo índice.

    Restricciones
    -------------
    - Las columnas de texto se descartan sin aviso.
    """
    return df.select_dtypes("number")


def _corridas(falta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inicio y largo de cada tramo consecutivo de True.

    Parámetros
    ----------
    falta : np.ndarray de bool (n,)
        Máscara, p. ej. de los NA.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (posición inicial, largo) de cada tramo; vacíos si no hay ninguno.

    Restricciones
    -------------
    - `falta` debe ser 1D y booleana.
    """
    b = np.diff(np.r_[0, falta.astype(np.int8), 0])
    ini, fin = np.flatnonzero(b == 1), np.flatnonzero(b == -1)
    return ini, fin - ini


def huecos(serie: pd.Series) -> pd.DataFrame:
    """Tramos consecutivos de NA de una columna.

    Parámetros
    ----------
    serie : pd.Series
        Columna de la serie cruda.

    Devuelve
    --------
    pd.DataFrame
        Una fila por hueco: inicio, fin (índice, ambos inclusive) y largo (en filas).

    Restricciones
    -------------
    - El largo cuenta filas: sólo equivale a tiempo si el calendario está completo.
    """
    ini, largo = _corridas(serie.isna().to_numpy())
    idx = serie.index
    return pd.DataFrame({"inicio": idx[ini], "fin": idx[ini + largo - 1], "largo": largo})


def resumen_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen de faltantes por columna.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.

    Devuelve
    --------
    pd.DataFrame
        Por columna: n (filas), n_na, pct_na, n_ceros, primer_dato, ultimo_dato y mayor_hueco
        (filas).

    Restricciones
    -------------
    - Los faltantes deben venir como NaN: las filas ausentes del calendario no se cuentan.
    """
    D = _numericas(df)
    falta = D.isna()
    return pd.DataFrame({
        "n": len(D),
        "n_na": falta.sum(),
        "pct_na": 100 * falta.mean(),
        "n_ceros": (D == 0).sum(),
        "primer_dato": D.apply(pd.Series.first_valid_index),
        "ultimo_dato": D.apply(pd.Series.last_valid_index),
        "mayor_hueco": [int(_corridas(falta[c].to_numpy())[1].max(initial=0)) for c in D],
    })


def faltantes_por_periodo(df: pd.DataFrame, periodo: str = "D") -> pd.DataFrame:
    """Cantidad de NA por período y columna.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.
    periodo : str, por defecto 'D'
        Regla de `resample`: "D", "W", "MS", ...

    Devuelve
    --------
    pd.DataFrame
        Período × columna, con el número de NA.

    Restricciones
    -------------
    - Requiere un `DatetimeIndex`, porque agrupa por día con `resample`.
    - Las filas ausentes del calendario no se cuentan como NA.
    """
    return _numericas(df).isna().resample(periodo).sum()


def observaciones_por_dia(df: pd.DataFrame) -> pd.DataFrame:
    """Observaciones (no NA) por día y columna.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.

    Devuelve
    --------
    pd.DataFrame
        Día × columna, con el número de observaciones.

    Restricciones
    -------------
    - Requiere un `DatetimeIndex`, porque agrupa por día con `resample`.
    """
    return _numericas(df).notna().resample("D").sum()


def _esperadas(df: pd.DataFrame) -> int:
    """Observaciones de un día completo: la moda de filas de calendario por día.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda con `DatetimeIndex`.

    Devuelve
    --------
    int
        Puntos por día, G.

    Restricciones
    -------------
    - Supone un calendario completo y regular en la mayoría de los días; los de 23 o 25 horas no
      alteran la moda.
    """
    return int(df.resample("D").size().mode().iloc[0])


def resumen_por_dia(df: pd.DataFrame) -> pd.DataFrame:
    """Días completos, incompletos y vacíos por columna.

    La fila "todas" cuenta un día como completo si lo está en todas las columnas y como vacío si lo
    está en todas.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.

    Devuelve
    --------
    pd.DataFrame
        Por columna: dias, G (observaciones esperadas por día), completos, incompletos, vacios y
        min_obs.

    Restricciones
    -------------
    - Requiere un `DatetimeIndex`, porque agrupa por día con `resample`.
    - G sale de la moda de filas por día (`_esperadas`).
    """
    n, G = observaciones_por_dia(df), _esperadas(df)
    r = pd.DataFrame({"dias": len(n), "G": G, "completos": (n >= G).sum(),
                      "incompletos": ((n > 0) & (n < G)).sum(), "vacios": (n == 0).sum(),
                      "min_obs": n.min()})
    completo, vacio = (n >= G).all(axis=1), (n == 0).all(axis=1)
    r.loc["todas"] = [len(n), G, int(completo.sum()), int((~completo & ~vacio).sum()),
                      int(vacio.sum()), int(n.min().min())]
    return r


def dias_menos_observaciones(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Los días con menos observaciones, sólo entre los incompletos o vacíos.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.
    n : int, por defecto 10
        Número máximo de días a mostrar.

    Devuelve
    --------
    pd.DataFrame
        Una fila por día: min_obs (mínimo entre columnas), columna_min, columnas_incompletas,
        columnas_vacias y faltan.

    Restricciones
    -------------
    - Requiere un `DatetimeIndex`, porque agrupa por día con `resample`.
    - Puede traer menos de `n` filas, o ninguna si todos los días están completos.
    """
    obs, G = observaciones_por_dia(df), _esperadas(df)
    r = pd.DataFrame({"min_obs": obs.min(axis=1), "columna_min": obs.idxmin(axis=1),
                      "columnas_incompletas": ((obs > 0) & (obs < G)).sum(axis=1),
                      "columnas_vacias": (obs == 0).sum(axis=1)})
    r = r[r["min_obs"] < G].sort_values("min_obs", kind="stable").head(n)
    return r.assign(faltan=G - r["min_obs"]).rename_axis("dia")


def distribucion(df: pd.DataFrame, cuantiles=CUANTILES) -> pd.DataFrame:
    """Estadísticos descriptivos por columna, sin los NA.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.
    cuantiles : iterable de float, por defecto CUANTILES
        Cuantiles a calcular, en [0, 1].

    Devuelve
    --------
    pd.DataFrame
        Por columna: n, media, desv, min, cuantiles (q1, q5, ...), max, asimetria y curtosis (en
        exceso).

    Restricciones
    -------------
    - Los NA se omiten; una columna sin datos da NaN.
    """
    D = _numericas(df)
    q = D.quantile(list(cuantiles)).T
    q.columns = [f"q{100 * c:g}" for c in cuantiles]
    return pd.concat([
        pd.DataFrame({"n": D.count(), "media": D.mean(), "desv": D.std(), "min": D.min()}),
        q,
        pd.DataFrame({"max": D.max(), "asimetria": D.skew(), "curtosis": D.kurt()}),
    ], axis=1)


def _limites(D: pd.DataFrame, metodo: str, umbral: float | None) -> tuple[pd.Series, pd.Series]:
    """Límites de atípicos por columna.

    "iqr": cuartiles ± umbral × rango intercuartílico. "mad": mediana ± umbral × 1.4826 × MAD.

    Parámetros
    ----------
    D : pd.DataFrame
        Columnas numéricas.
    metodo : {"iqr", "mad"}
        Regla de atípicos.
    umbral : float o None
        Multiplicador; None usa 1.5 (iqr) o 3.5 (mad).

    Devuelve
    --------
    tuple[pd.Series, pd.Series]
        (límite inferior, límite superior), por columna.

    Restricciones
    -------------
    - ValueError si `metodo` no es uno de los dos.
    - Si más de la mitad de los datos son iguales, la dispersión puede ser cero y los límites
      coincidir.
    """
    if metodo == "iqr":
        k = 1.5 if umbral is None else umbral
        q1, q3 = D.quantile(0.25), D.quantile(0.75)
        return q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    if metodo == "mad":
        k = 3.5 if umbral is None else umbral
        med = D.median()
        escala = 1.4826 * (D - med).abs().median()
        return med - k * escala, med + k * escala
    raise ValueError("metodo debe ser 'iqr' o 'mad'.")


def resumen_atipicos(df: pd.DataFrame, metodo: str = "iqr", umbral: float | None = None) -> pd.DataFrame:
    """Límites, cantidad y porcentaje de atípicos por columna.

    Parámetros
    ----------
    df : pd.DataFrame
        Serie cruda fecha × columnas, con `DatetimeIndex`; sólo se usan las columnas numéricas.
    metodo : {"iqr", "mad"}, por defecto 'iqr'
        Regla de atípicos (ver `_limites`).
    umbral : float o None, por defecto None
        Multiplicador; None usa 1.5 (iqr) o 3.5 (mad).

    Devuelve
    --------
    pd.DataFrame
        Por columna: limite_inf, limite_sup, n_atipicos y pct_atipicos (sobre los datos no NA).

    Restricciones
    -------------
    - ValueError si `metodo` no es válido.
    - Sólo informa: no elimina ni corrige valores.
    - Los límites salen de toda la columna; no consideran estacionalidad ni tendencia.
    """
    D = _numericas(df)
    inf, sup = _limites(D, metodo, umbral)
    m = D.lt(inf, axis=1) | D.gt(sup, axis=1)
    return pd.DataFrame({"limite_inf": inf, "limite_sup": sup, "n_atipicos": m.sum(),
                         "pct_atipicos": 100 * m.sum() / D.count()})
