"""Descriptivo genérico de una serie cruda: un `DataFrame` fecha × columnas (velas, estaciones,
clientes). Sirve igual para las tres series de `datos`; sólo usa las columnas numéricas."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["dias_menos_observaciones", "distribucion", "faltantes_por_periodo", "huecos",
           "marcar_atipicos", "observaciones_por_dia", "resumen_atipicos", "resumen_faltantes",
           "resumen_por_dia"]

CUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def _numericas(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes("number")


def _corridas(falta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inicio y largo de cada tramo consecutivo de True."""
    b = np.diff(np.r_[0, falta.astype(np.int8), 0])
    ini, fin = np.flatnonzero(b == 1), np.flatnonzero(b == -1)
    return ini, fin - ini


def huecos(serie: pd.Series) -> pd.DataFrame:
    """Tramos consecutivos de NA de una columna: inicio, fin y largo (en filas)."""
    ini, largo = _corridas(serie.isna().to_numpy())
    idx = serie.index
    return pd.DataFrame({"inicio": idx[ini], "fin": idx[ini + largo - 1], "largo": largo})


def resumen_faltantes(df: pd.DataFrame) -> pd.DataFrame:
    """Por columna: filas, NA, % NA, ceros, primer y último dato, y el mayor hueco (filas)."""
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
    """Cantidad de NA por `periodo` (regla de `resample`: "D", "W", "MS", ...) y columna."""
    return _numericas(df).isna().resample(periodo).sum()


def observaciones_por_dia(df: pd.DataFrame) -> pd.DataFrame:
    """Observaciones (no NA) por día y columna."""
    return _numericas(df).notna().resample("D").sum()


def _esperadas(df: pd.DataFrame) -> int:
    """Observaciones de un día completo: la moda de filas de calendario por día."""
    return int(df.resample("D").size().mode().iloc[0])


def resumen_por_dia(df: pd.DataFrame) -> pd.DataFrame:
    """Por columna: días, observaciones esperadas por día (G), días completos, incompletos y
    vacíos, y el mínimo de observaciones en un día. La fila "todas" cuenta un día como
    completo si lo está en todas las columnas y como vacío si lo está en todas."""
    n, G = observaciones_por_dia(df), _esperadas(df)
    r = pd.DataFrame({"dias": len(n), "G": G, "completos": (n >= G).sum(),
                      "incompletos": ((n > 0) & (n < G)).sum(), "vacios": (n == 0).sum(),
                      "min_obs": n.min()})
    completo, vacio = (n >= G).all(axis=1), (n == 0).all(axis=1)
    r.loc["todas"] = [len(n), G, int(completo.sum()), int((~completo & ~vacio).sum()),
                      int(vacio.sum()), int(n.min().min())]
    return r


def dias_menos_observaciones(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Los `n` días con menos observaciones (sólo incompletos o vacíos): el mínimo entre
    columnas, la columna donde ocurre, y cuántas columnas quedan incompletas o vacías ese día."""
    obs, G = observaciones_por_dia(df), _esperadas(df)
    r = pd.DataFrame({"min_obs": obs.min(axis=1), "columna_min": obs.idxmin(axis=1),
                      "columnas_incompletas": ((obs > 0) & (obs < G)).sum(axis=1),
                      "columnas_vacias": (obs == 0).sum(axis=1)})
    r = r[r["min_obs"] < G].sort_values("min_obs", kind="stable").head(n)
    return r.assign(faltan=G - r["min_obs"]).rename_axis("dia")


def distribucion(df: pd.DataFrame, cuantiles=CUANTILES) -> pd.DataFrame:
    """Por columna, sin NA: n, media, desviación, mínimo, cuantiles, máximo, asimetría y curtosis
    (en exceso)."""
    D = _numericas(df)
    q = D.quantile(list(cuantiles)).T
    q.columns = [f"q{100 * c:g}" for c in cuantiles]
    return pd.concat([
        pd.DataFrame({"n": D.count(), "media": D.mean(), "desv": D.std(), "min": D.min()}),
        q,
        pd.DataFrame({"max": D.max(), "asimetria": D.skew(), "curtosis": D.kurt()}),
    ], axis=1)


def _limites(D: pd.DataFrame, metodo: str, umbral: float | None) -> tuple[pd.Series, pd.Series]:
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


def marcar_atipicos(df: pd.DataFrame, metodo: str = "iqr", umbral: float | None = None) -> pd.DataFrame:
    """Máscara fecha × columna de valores fuera de los límites de cada columna.

    "iqr": fuera de [Q1 − k·IQR, Q3 + k·IQR], k = 1.5 por defecto.
    "mad": |x − mediana| > k·1.4826·MAD, k = 3.5 por defecto.
    NA nunca es atípico."""
    D = _numericas(df)
    inf, sup = _limites(D, metodo, umbral)
    return D.lt(inf, axis=1) | D.gt(sup, axis=1)


def resumen_atipicos(df: pd.DataFrame, metodo: str = "iqr", umbral: float | None = None) -> pd.DataFrame:
    """Por columna: límites, cantidad y % de atípicos (sobre los datos no NA)."""
    D = _numericas(df)
    inf, sup = _limites(D, metodo, umbral)
    m = D.lt(inf, axis=1) | D.gt(sup, axis=1)
    return pd.DataFrame({"limite_inf": inf, "limite_sup": sup, "n_atipicos": m.sum(),
                         "pct_atipicos": 100 * m.sum() / D.count()})
