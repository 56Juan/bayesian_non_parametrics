"""Metricas de evaluacion para predicciones de curvas, una funcion por metrica.

Bloque A, error puntual: mae_f, rmse_f, linf_medio, linf_max.
Bloque B, intervalos de prediccion: mpiw, picp, picp_simultaneo, winkler,
winkler_max_medio, winkler_max_glob.

Convencion: X_obs, X_pred, li, ls son (n, G) -n origenes, G puntos de la
grilla `tau`-, y cada metrica devuelve un escalar. Las ventanas se evaluan
cortando las filas: `evaluar(X_obs[s], X_pred[s], tau, li[s], ls[s])`.

Funciones
---------
- `mae_f(X_obs, X_pred, tau, ...)`: calcula la norma L1 del error, promediada sobre los orígenes.
- `rmse_f(X_obs, X_pred, tau, ...)`: calcula la raíz del MSE agregado sobre orígenes y dominio.
- `linf_medio(X_obs, X_pred)`: calcula el error máximo por curva, promediado sobre los orígenes.
- `linf_max(X_obs, X_pred)`: calcula el peor error de todos los orígenes y puntos.
- `winkler_puntual(X_obs, li, ls, ...)`: calcula el interval score de Winkler elemento a elemento.
- `mpiw(li, ls, tau, ...)`: calcula el ancho medio del intervalo, integrado sobre el dominio.
- `picp(X_obs, li, ls)`: calcula la cobertura por punto (origen, τ).
- `picp_simultaneo(X_obs, li, ls)`: calcula la fracción de curvas completamente contenidas en la
  banda.
- `winkler(X_obs, li, ls, tau, ...)`: calcula el Winkler integrado sobre el dominio y promediado
  sobre los orígenes.
- `winkler_max_medio(X_obs, li, ls, ...)`: calcula el peor punto de Winkler por curva, promediado
  sobre los orígenes.
- `winkler_max_glob(X_obs, li, ls, ...)`: calcula el peor punto de Winkler de todos los orígenes.
- `evaluar(X_obs, X_pred, tau, ...)`: calcula las 10 métricas de un pronóstico; las de intervalos,
  sólo si se da la banda.
- `ventanas(n, w, ...)`: recorre ventanas de `w` orígenes consecutivos, cada `paso`.
- `evaluar_ventanas(X_obs, X_pred, tau, w, ...)`: aplica `evaluar` en cada ventana móvil de la
  prueba.
- `evaluar_separado(X_obs, X_rep, X_pred, tau, ...)`: calcula las métricas contra la curva
  representada (modelo) y contra la observada (total), el error de la base y la diferencia.
- `descomponer_rmse(X_obs, X_rep, X_pred, tau, ...)`: reparte el RMSE_F entre base y modelo y,
  con la curva truncada, entre truncamiento y dinámica.
"""

from __future__ import annotations

from typing import Dict, Iterator

import numpy as np
import pandas as pd

from ..utils.quadrature import pesos_normalizados

__all__ = [
    "METRICAS_A", "METRICAS_B",
    "mae_f", "rmse_f", "linf_medio", "linf_max",
    "mpiw", "picp", "picp_simultaneo",
    "winkler", "winkler_max_medio", "winkler_max_glob",
    "winkler_puntual", "evaluar", "ventanas", "evaluar_ventanas",
    "evaluar_separado", "descomponer_rmse",
]

METRICAS_A = ["mae_f", "rmse_f", "linf_medio", "linf_max"]
METRICAS_B = ["mpiw", "picp", "picp_simultaneo", "winkler",
              "winkler_max_medio", "winkler_max_glob"]


def _2d(a) -> np.ndarray:
    """Convierte a matriz de floats con al menos dos dimensiones.

    Parámetros
    ----------
    a : array-like
        Curva (G,) o matriz (n, G).

    Devuelve
    --------
    np.ndarray (n, G)
        La misma información; una curva suelta pasa a (1, G).

    Restricciones
    -------------
    - Los valores deben ser convertibles a float; los NaN se conservan.
    """
    return np.atleast_2d(np.asarray(a, dtype=float))


def _chequear(*arr) -> None:
    """Comprueba que todas las matrices tengan la misma forma.

    Parámetros
    ----------
    *arr : np.ndarray
        Matrices a comparar.

    Devuelve
    --------
    None
        Sólo valida.

    Restricciones
    -------------
    - ValueError si hay formas distintas. No revisa los valores.
    """
    if len({a.shape for a in arr}) != 1:
        raise ValueError(f"Formas incompatibles: {[a.shape for a in arr]}.")


def _abs_error(X_obs, X_pred):
    """Error absoluto punto a punto, común a las métricas de error.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.

    Devuelve
    --------
    np.ndarray (n, G)
        |X_pred - X_obs|.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    O, P = _2d(X_obs), _2d(X_pred)
    _chequear(O, P)
    return np.abs(P - O)


# ---------------------------------------------------------------- Error puntual

def mae_f(X_obs, X_pred, tau, pesos_tau=None) -> float:
    """Norma L1 del error, promediada sobre los orígenes.

    Métrica del Bloque A (error puntual): integra |e_t(τ)| sobre τ y promedia en t.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    float
        MAE funcional, en las unidades de las curvas; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    return float((_abs_error(X_obs, X_pred) @ pesos_normalizados(tau, pesos_tau)).mean())


def rmse_f(X_obs, X_pred, tau, pesos_tau=None) -> float:
    """Raíz del MSE agregado sobre orígenes y dominio.

    Métrica principal del Bloque A. No es el promedio de los RMSE de cada origen: la raíz se toma
    al final.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    float
        RMSE funcional, en las unidades de las curvas; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    E = _abs_error(X_obs, X_pred)
    return float(np.sqrt(((E ** 2) @ pesos_normalizados(tau, pesos_tau)).mean()))


def linf_medio(X_obs, X_pred) -> float:
    """Error máximo por curva, promediado sobre los orígenes.

    Métrica del Bloque A: mide el peor punto típico de una curva pronosticada.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.

    Devuelve
    --------
    float
        Media en t de max_τ |e_t(τ)|; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - No usa cuadratura: el máximo es sobre los puntos de la grilla.
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    return float(_abs_error(X_obs, X_pred).max(axis=1).mean())


def linf_max(X_obs, X_pred) -> float:
    """Peor error de todos los orígenes y puntos.

    Métrica del Bloque A: caso extremo de la prueba.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.

    Devuelve
    --------
    float
        max_{t, τ} |e_t(τ)|; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - Depende de un solo punto, así que es sensible a atípicos.
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    return float(_abs_error(X_obs, X_pred).max())


# ---------------------------------------------------------------- Intervalos

def winkler_puntual(X_obs, li, ls, nivel: float = 0.95) -> np.ndarray:
    """Interval score de Winkler elemento a elemento; menor es mejor.

    Ancho de la banda más una penalización 2 / (1 - nivel) por la distancia a la banda cuando la
    observación queda fuera. Es la base de `winkler`, `winkler_max_medio` y `winkler_max_glob`.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).

    Devuelve
    --------
    np.ndarray (n, G)
        Puntaje de cada (origen, τ).

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - ValueError si algún límite superior queda bajo el inferior.
    - `nivel` debe estar en (0, 1); no se valida aquí.
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    if np.any(U < L):
        raise ValueError("Hay intervalos con ls < li.")
    a = 1.0 - nivel
    return (U - L) + (2 / a) * np.maximum(L - y, 0) + (2 / a) * np.maximum(y - U, 0)


def mpiw(li, ls, tau, pesos_tau=None) -> float:
    """Ancho medio del intervalo, integrado sobre el dominio.

    Métrica del Bloque B. Se lee junto con la cobertura: una banda angosta sólo sirve si cubre.

    Parámetros
    ----------
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    float
        Ancho medio, en las unidades de las curvas.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - No comprueba el orden de los límites: con `ls` < `li` el ancho sale negativo.
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    - No filtra NaN: un valor faltante se propaga al resultado.
    """
    L, U = _2d(li), _2d(ls)
    _chequear(L, U)
    return float(((U - L) @ pesos_normalizados(tau, pesos_tau)).mean())


def picp(X_obs, li, ls) -> float:
    """Cobertura por punto (origen, τ).

    Métrica del Bloque B: se compara con el nivel nominal de una banda puntual.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.

    Devuelve
    --------
    float
        Fracción de puntos dentro de la banda, en [0, 1]; los bordes cuentan como dentro.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - Todos los puntos pesan igual: no usa cuadratura.
    - Con un NaN en cualquiera de las matrices devuelve NaN, como las demás métricas.
    """
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    if np.isnan(y).any() or np.isnan(L).any() or np.isnan(U).any():
        return float("nan")
    return float(((y >= L) & (y <= U)).mean())


def picp_simultaneo(X_obs, li, ls) -> float:
    """Fracción de curvas completamente contenidas en la banda.

    Métrica del Bloque B: se compara con el nivel nominal de una banda simultánea.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.

    Devuelve
    --------
    float
        Fracción de curvas sin ningún punto fuera, en [0, 1].

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - Con un NaN en cualquiera de las matrices devuelve NaN, como las demás métricas.
    """
    y, L, U = _2d(X_obs), _2d(li), _2d(ls)
    _chequear(y, L, U)
    if np.isnan(y).any() or np.isnan(L).any() or np.isnan(U).any():
        return float("nan")
    return float(((y >= L) & (y <= U)).all(axis=1).mean())


def winkler(X_obs, li, ls, tau, nivel: float = 0.95, pesos_tau=None) -> float:
    """Winkler integrado sobre el dominio y promediado sobre los orígenes.

    Métrica principal del Bloque B: resume ancho y cobertura en un solo número.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    float
        Interval score medio; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - ValueError si algún límite superior queda bajo el inferior.
    - `nivel` debe estar en (0, 1); no se valida aquí.
    - `pesos_tau` debe tener un valor no negativo por punto, y no se acepta junto con un `Dominio`
      (ValueError).
    """
    W = winkler_puntual(X_obs, li, ls, nivel)
    return float((W @ pesos_normalizados(tau, pesos_tau)).mean())


def winkler_max_medio(X_obs, li, ls, nivel: float = 0.95) -> float:
    """Peor punto de Winkler por curva, promediado sobre los orígenes.

    Métrica del Bloque B.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).

    Devuelve
    --------
    float
        Media en t de max_τ del puntaje; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - ValueError si algún límite superior queda bajo el inferior.
    - `nivel` debe estar en (0, 1); no se valida aquí.
    """
    return float(winkler_puntual(X_obs, li, ls, nivel).max(axis=1).mean())


def winkler_max_glob(X_obs, li, ls, nivel: float = 0.95) -> float:
    """Peor punto de Winkler de todos los orígenes.

    Métrica del Bloque B: caso extremo de la banda.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    li : array-like (n, G)
        Límite inferior de la banda.
    ls : array-like (n, G)
        Límite superior de la banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).

    Devuelve
    --------
    float
        Máximo del puntaje sobre orígenes y puntos; menor es mejor.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - ValueError si algún límite superior queda bajo el inferior.
    - `nivel` debe estar en (0, 1); no se valida aquí.
    """
    return float(winkler_puntual(X_obs, li, ls, nivel).max())


# ------------------------------------------------------------- Interfaz comun

def evaluar(X_obs, X_pred, tau, li=None, ls=None, nivel: float = 0.95,
            pesos_tau=None) -> Dict[str, float]:
    """Las 10 métricas de un pronóstico de curvas.

    Interfaz común del módulo: el Bloque A siempre, y el Bloque B sólo si se entregan `li` y `ls`.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, una por fila.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    li : array-like (n, G) o None, por defecto None
        Límite inferior de la banda.
    ls : array-like (n, G) o None, por defecto None
        Límite superior de la banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict[str, float]
        {métrica: valor}, con las claves de `METRICAS_A` y, si hay banda, las de `METRICAS_B`.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError. Una curva suelta (G,) se
      trata como (1, G).
    - Si falta uno de los dos límites, el otro se ignora sin aviso.
    - ValueError si algún límite superior queda bajo el inferior.
    - `nivel` debe ser el mismo con que se construyó la banda.
    """
    out = {"mae_f": mae_f(X_obs, X_pred, tau, pesos_tau),
           "rmse_f": rmse_f(X_obs, X_pred, tau, pesos_tau),
           "linf_medio": linf_medio(X_obs, X_pred),
           "linf_max": linf_max(X_obs, X_pred)}
    if li is not None and ls is not None:
        out.update({
            "mpiw": mpiw(li, ls, tau, pesos_tau),
            "picp": picp(X_obs, li, ls),
            "picp_simultaneo": picp_simultaneo(X_obs, li, ls),
            "winkler": winkler(X_obs, li, ls, tau, nivel, pesos_tau),
            "winkler_max_medio": winkler_max_medio(X_obs, li, ls, nivel),
            "winkler_max_glob": winkler_max_glob(X_obs, li, ls, nivel)})
    return out


def ventanas(n: int, w: int, paso: int = 1) -> Iterator[slice]:
    """Recorre ventanas de `w` orígenes consecutivos, cada `paso`.

    Parámetros
    ----------
    n : int
        Número total de orígenes.
    w : int
        Largo de la ventana.
    paso : int, por defecto 1
        Orígenes entre el inicio de una ventana y el de la siguiente.

    Devuelve
    --------
    Iterator[slice]
        Un slice de filas por ventana; todas tienen largo `w`.

    Restricciones
    -------------
    - 1 <= w <= n (ValueError, al empezar a recorrer el iterador).
    - `paso` debe ser >= 1; los orígenes finales que no completan una ventana quedan fuera.
    """
    if not 1 <= w <= n:
        raise ValueError(f"w={w} fuera de [1, {n}].")
    for ini in range(0, n - w + 1, paso):
        yield slice(ini, ini + w)


def evaluar_ventanas(X_obs, X_pred, tau, w: int, li=None, ls=None, paso: int = 1,
                     **kw) -> pd.DataFrame:
    """Aplica `evaluar` en cada ventana móvil de la prueba.

    Muestra cómo cambia el desempeño en el tiempo.

    Parámetros
    ----------
    X_obs : np.ndarray (n, G)
        Curvas observadas, en orden temporal.
    X_pred : np.ndarray (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    w : int
        Largo de la ventana, en orígenes.
    li : np.ndarray (n, G) o None, por defecto None
        Límite inferior de la banda.
    ls : np.ndarray (n, G) o None, por defecto None
        Límite superior de la banda.
    paso : int, por defecto 1
        Orígenes entre ventanas consecutivas.
    **kw : dict
        `nivel` y `pesos_tau` de `evaluar`.

    Devuelve
    --------
    pd.DataFrame
        Una fila por ventana: `t_centro` (origen central) y las métricas.

    Restricciones
    -------------
    - 1 <= w <= n (ValueError).
    - Las matrices deben admitir cortes por filas (arreglos de NumPy, no listas de `DataFrame`).
    - Con `paso` < `w` las ventanas se solapan: sus métricas no son independientes.
    """
    n = _2d(X_obs).shape[0]
    filas = []
    for s in ventanas(n, w, paso):
        f = evaluar(X_obs[s], X_pred[s], tau,
                    None if li is None else li[s], None if ls is None else ls[s], **kw)
        filas.append({"t_centro": s.start + w // 2, **f})
    return pd.DataFrame(filas)


# ------------------------------------------------- Error de la base y del modelo

def evaluar_separado(X_obs, X_rep, X_pred, tau, li=None, ls=None, nivel: float = 0.95,
                     pesos_tau=None) -> pd.DataFrame:
    """Las métricas separando lo que viene de la base de lo que viene del modelo.

    Cada métrica de `evaluar` se calcula contra la curva representada y contra la observada, con
    el mismo pronóstico y la misma banda.

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, sin representar.
    X_rep : array-like (n, G)
        Las mismas curvas representadas en la base.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    li : array-like (n, G) o None, por defecto None
        Límite inferior de la banda.
    ls : array-like (n, G) o None, por defecto None
        Límite superior de la banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Una fila por métrica y las columnas
        `base` (observada contra representada; NaN en las de intervalos),
        `modelo` (representada contra pronóstico o banda),
        `total` (observada contra pronóstico o banda) y
        `delta` = total - modelo.

    Restricciones
    -------------
    - Las de `evaluar`.
    - Las columnas no se suman; para repartir el error cuadrático usar `descomponer_rmse`.
    - En `picp` y `picp_simultaneo` el deterioro es `delta` < 0; en los Winkler, `delta` > 0.
      `mpiw` no depende del objetivo, así que su `delta` es 0.
    - Los `delta` de las métricas de máximo pueden comparar puntos o días distintos.
    - Para una banda calibrada con residuos contra la observada, llamar otra vez con esa banda y
      leer `total`.
    """
    out = pd.DataFrame({
        "base": pd.Series(evaluar(X_obs, X_rep, tau, pesos_tau=pesos_tau)),
        "modelo": pd.Series(evaluar(X_rep, X_pred, tau, li, ls, nivel, pesos_tau)),
        "total": pd.Series(evaluar(X_obs, X_pred, tau, li, ls, nivel, pesos_tau))})
    out["delta"] = out["total"] - out["modelo"]
    nombres = [m for m in METRICAS_A + METRICAS_B if m in out.index]
    return out.loc[nombres].rename_axis("metrica")


def descomponer_rmse(X_obs, X_rep, X_pred, tau, X_trunc=None, pesos_tau=None) -> Dict[str, float]:
    """RMSE_F total repartido entre la base y el modelo.

    Si la base proyecta con los mismos pesos que la métrica y el pronóstico está en el espacio de
    la base, rmse_total² = rmse_base² + rmse_modelo². Con `X_trunc`, además
    rmse_modelo² = rmse_trunc² + rmse_din².

    Parámetros
    ----------
    X_obs : array-like (n, G)
        Curvas observadas, sin representar.
    X_rep : array-like (n, G)
        Las mismas curvas representadas en la base.
    X_pred : array-like (n, G)
        Curvas pronosticadas, alineadas con `X_obs`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    X_trunc : array-like (n, G) o None, por defecto None
        `X_rep` truncada a las componentes del modelo: μ + P_d(X_rep - μ), con μ y las
        autofunciones de entrenamiento.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict[str, float]
        `rmse_base`, `rmse_modelo`, `rmse_total`; `cruzado` = total² - base² - modelo²;
        `prop_base`, `prop_modelo` (sobre total²). Con `X_trunc`, también `rmse_trunc`,
        `rmse_din`, `cruzado_modelo` = modelo² - trunc² - din², `prop_trunc` y `prop_din`.

    Restricciones
    -------------
    - Todas las matrices deben tener la misma forma; si no, ValueError.
    - `cruzado` y `cruzado_modelo` deben ser ~0; si no, las partes no suman y las proporciones no
      son un reparto (p. ej. un pronóstico punto a punto que sale del espacio de la base).
    - Las proporciones son NaN si el error total es 0.
    """
    total2 = rmse_f(X_obs, X_pred, tau, pesos_tau) ** 2
    partes = {"base": rmse_f(X_obs, X_rep, tau, pesos_tau),
              "modelo": rmse_f(X_rep, X_pred, tau, pesos_tau)}
    out = {f"rmse_{k}": v for k, v in partes.items()}
    out["rmse_total"] = float(np.sqrt(total2))
    out["cruzado"] = total2 - partes["base"] ** 2 - partes["modelo"] ** 2
    if X_trunc is not None:
        trunc = rmse_f(X_rep, X_trunc, tau, pesos_tau)
        din = rmse_f(X_trunc, X_pred, tau, pesos_tau)
        out.update(rmse_trunc=trunc, rmse_din=din,
                   cruzado_modelo=partes["modelo"] ** 2 - trunc ** 2 - din ** 2)
        partes.update(trunc=trunc, din=din)
    for k, v in partes.items():
        out[f"prop_{k}"] = v ** 2 / total2 if total2 > 0 else float("nan")
    return out
