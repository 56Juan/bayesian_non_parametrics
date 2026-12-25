"""Correlaciones en el tiempo de una serie de curvas, para elegir rezagos.

Escalares: resúmenes diarios de la curva (nivel, desviación, ...), su autocorrelación simple y
parcial, y la correlación entre resúmenes del mismo día y de días anteriores.

Funcionales: con C_h la autocovarianza de rezago h y ||·|| la norma de Hilbert-Schmidt,
    FACF(h) = ||C_h|| / tr(C_0),
y FPACF(h) es lo mismo entre dos residuos: el de X_t y el de X_{t-h}, cada uno regresado sobre los
h - 1 días intermedios (en las primeras autofunciones). Mestre, Portela, Rice, Muñoz San Roque y
Alonso (2021), CSDA 155, 107108, doi 10.1016/j.csda.2020.107108; mismas fórmulas que su paquete R
`fdaACF`, salvo que aquí la regresión es un VAR por MCO y la banda usa una ji-cuadrado escalada.

Son normas: valen entre 0 y 1, no tienen signo y bajo ruido blanco no son cero. El signo se lee en
`correlacion_rezagada`.

Funciones
---------
- `resumenes_diarios(X, tau, ...)`: resume cada curva en escalares, una fila por día.
- `autocorrelacion(x, rezagos)`: calcula la autocorrelación muestral de una serie escalar.
- `autocorrelacion_parcial(x, rezagos)`: calcula la autocorrelación parcial, por Durbin-Levinson.
- `correlacion_rezagada(X, h, ...)`: correlaciona las columnas del día t con las del día t - h.
- `banda_facf(X, tau, ...)`: calcula el límite de la FACF bajo ruido blanco funcional.
- `facf(X, tau, ...)`: calcula la autocorrelación funcional.
- `fpacf(X, tau, ...)`: calcula la autocorrelación parcial funcional.
- `caracteristicas(X, tau, unidades, ...)`: resume las características de la serie en una columna.
- `rezagos_candidatos(X, tau, ...)`: tabula los rezagos cuya correlación parcial supera la banda.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..utils.curvas import curvas
from ..utils.quadrature import como_dominio

__all__ = ["autocorrelacion", "autocorrelacion_parcial", "banda_facf", "caracteristicas",
           "correlacion_rezagada", "facf", "fpacf", "resumenes_diarios", "rezagos_candidatos"]


# ---------------------------------------------------------------- escalares

def resumenes_diarios(X, tau, unidades=None) -> pd.DataFrame:
    """Resume cada curva en escalares, una fila por día.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    unidades : array-like de fechas (T,) o None, por defecto None
        Fecha de cada curva; None numera las filas.

    Devuelve
    --------
    pd.DataFrame (T, 6)
        nivel (∫X_t), desviacion (dentro del día), minimo, maximo, primero y ultimo.

    Restricciones
    -------------
    - Curvas sin NaN y con G puntos (ValueError).
    """
    dom = como_dominio(tau)
    X = curvas(X, dom.tau.size)
    nivel = X @ dom.w
    return pd.DataFrame({"nivel": nivel,
                         "desviacion": np.sqrt((X - nivel[:, None]) ** 2 @ dom.w),
                         "minimo": X.min(axis=1), "maximo": X.max(axis=1),
                         "primero": X[:, 0], "ultimo": X[:, -1]},
                        index=None if unidades is None else pd.DatetimeIndex(unidades))


def autocorrelacion(x, rezagos: int) -> np.ndarray:
    """Autocorrelación muestral de una serie escalar.

    Parámetros
    ----------
    x : array-like (n,)
        Serie en orden temporal; se centra internamente.
    rezagos : int
        Mayor rezago.

    Devuelve
    --------
    np.ndarray (rezagos + 1,)
        Autocorrelaciones de los rezagos 0..rezagos; la primera es 1.

    Restricciones
    -------------
    - 1 <= rezagos < n y serie finita y no constante (ValueError).
    - Divide todas las autocovarianzas por n.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if not 1 <= rezagos < n:
        raise ValueError("rezagos debe estar entre 1 y n - 1.")
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("La serie debe ser finita y no constante.")
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * n)                                 # relleno con ceros: sin vuelta
    c = np.fft.irfft(f * f.conj(), 2 * n)[:rezagos + 1]
    return c / c[0]


def autocorrelacion_parcial(x, rezagos: int) -> np.ndarray:
    """Autocorrelación parcial, por la recursión de Durbin-Levinson.

    La de rezago h es la correlación con el día t - h una vez descontados los h - 1 intermedios:
    sugiere hasta qué rezago llega un AR.

    Parámetros
    ----------
    x : array-like (n,)
        Serie en orden temporal; se centra internamente.
    rezagos : int
        Mayor rezago.

    Devuelve
    --------
    np.ndarray (rezagos + 1,)
        Autocorrelaciones parciales de los rezagos 0..rezagos; la primera es 1.

    Restricciones
    -------------
    - Las de `autocorrelacion`.
    """
    r = autocorrelacion(x, rezagos)
    out, phi, v = np.ones(rezagos + 1), np.zeros(0), 1.0
    for h in range(1, rezagos + 1):
        k = (r[h] - phi @ r[h - 1:0:-1]) / v
        phi = np.r_[phi - k * phi[::-1], k]
        v *= 1 - k**2
        out[h] = k
    return out


# ---------------------------------------------------------------- escalares y curvas

def correlacion_rezagada(X, h: int = 1, solo_diagonal: bool = False):
    """Correlación de Pearson entre las columnas del día t y las del día t - h.

    Con los resúmenes diarios da una matriz resumen × resumen; con las curvas, la superficie
    corr(X_t(τ), X_{t-h}(s)). Con h = 0 es la correlación dentro del mismo día.

    Parámetros
    ----------
    X : pd.DataFrame o array-like (T, K)
        Una fila por día, en orden temporal.
    h : int, por defecto 1
        Rezago, en días.
    solo_diagonal : bool, por defecto False
        True devuelve sólo la correlación de cada columna con ella misma h días antes.

    Devuelve
    --------
    pd.DataFrame o np.ndarray (K, K), o np.ndarray (K,) con `solo_diagonal`
        Fila = día t, columna = día t - h. DataFrame si X lo era.

    Restricciones
    -------------
    - 0 <= h <= T - 3 (ValueError); días contiguos y sin NaN.
    - Una columna constante da NaN.
    """
    A = np.asarray(X, dtype=float)
    T = A.shape[0]
    if not 0 <= h <= T - 3:
        raise ValueError(f"h={h} fuera de [0, {T - 3}].")

    def tipificar(M):
        """Centra y escala las columnas de M a norma uno.

        Parámetros
        ----------
        M : np.ndarray (n, K)
            Columnas a tipificar.

        Devuelve
        --------
        np.ndarray (n, K)
            Columnas centradas y de norma uno.

        Restricciones
        -------------
        - Una columna constante queda NaN, sin aviso.
        """
        M = M - M.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return M / np.sqrt((M**2).sum(axis=0))

    hoy, antes = tipificar(A[h:]), tipificar(A[:T - h])
    if solo_diagonal:
        return (hoy * antes).sum(axis=0)
    R = hoy.T @ antes
    return pd.DataFrame(R, X.columns, X.columns) if isinstance(X, pd.DataFrame) else R


# ---------------------------------------------------------------- funcionales

def _centradas(X, dom) -> np.ndarray:
    """Curvas centradas y multiplicadas por √w: la norma L2 pasa a ser la euclidiana.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal.
    dom : Dominio
        Grilla y pesos de cuadratura.

    Devuelve
    --------
    np.ndarray (T, G)
        Curvas listas para productos matriciales.

    Restricciones
    -------------
    - Curvas sin NaN y con G puntos (ValueError).
    """
    X = curvas(X, dom.tau.size)
    return (X - X.mean(axis=0)) * np.sqrt(dom.w)


def _chequear_rezagos(T: int, rezagos: int) -> None:
    """Valida el mayor rezago contra el número de curvas.

    Parámetros
    ----------
    T : int
        Número de curvas.
    rezagos : int
        Mayor rezago.

    Devuelve
    --------
    None
        No devuelve nada; sólo valida.

    Restricciones
    -------------
    - 1 <= rezagos < T (ValueError).
    """
    if not 1 <= rezagos < T:
        raise ValueError(f"rezagos={rezagos} fuera de [1, {T - 1}].")


def banda_facf(X, tau, nivel: float = 0.95) -> float:
    """Límite superior de la FACF si las curvas fueran ruido blanco funcional.

    En ese caso T ||C_h||² tiende a Σ_ij λ_i λ_j χ²_1, con λ_i los autovalores de C_0: el límite es
    el mismo en todos los rezagos. El cuantil se aproxima con una ji-cuadrado escalada de igual
    media y varianza (Welch-Satterthwaite).

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    nivel : float, por defecto 0.95
        Probabilidad de quedar bajo el límite, en cada rezago por separado.

    Devuelve
    --------
    float
        Límite, en la escala de la FACF.

    Restricciones
    -------------
    - `nivel` en (0, 1) (ValueError).
    - Supone curvas independientes e idénticamente distribuidas: con volatilidad cambiante el
      límite queda corto. No corrige por mirar muchos rezagos a la vez.
    - En la FPACF vale para rezagos mayores que el orden del modelo; en los menores queda corto.
    """
    if not 0 < nivel < 1:
        raise ValueError("nivel debe estar en (0, 1).")
    Z = _centradas(X, como_dominio(tau))
    T = Z.shape[0]
    lam = np.linalg.svd(Z, compute_uv=False) ** 2 / T
    s1, s2 = lam.sum(), (lam**2).sum()
    media, var = s1**2, 2 * s2**2
    gl = 2 * media**2 / var
    return float(np.sqrt(media / gl * stats.chi2.ppf(nivel, gl) / T) / s1)


def facf(X, tau, rezagos: int = 14) -> pd.Series:
    """Autocorrelación funcional: ||C_h|| / tr(C_0), h = 1..rezagos.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    rezagos : int, por defecto 14
        Mayor rezago, en días.

    Devuelve
    --------
    pd.Series (rezagos,)
        Un valor en [0, 1] por rezago.

    Restricciones
    -------------
    - 1 <= rezagos < T y curvas sin NaN (ValueError).
    - Sin signo; se compara con `banda_facf`, no con cero.
    """
    Z = _centradas(X, como_dominio(tau))
    T = Z.shape[0]
    _chequear_rezagos(T, rezagos)
    tr = (Z**2).sum()
    return pd.Series({h: np.linalg.norm(Z[h:].T @ Z[:T - h]) / tr for h in range(1, rezagos + 1)},
                     name="facf").rename_axis("rezago")


def fpacf(X, tau, rezagos: int = 14, componentes: int = 5) -> pd.Series:
    """Autocorrelación parcial funcional, h = 1..rezagos.

    Para h > 1 regresa X_t sobre los h - 1 días anteriores y X_{t-h} sobre los h - 1 siguientes
    (los mismos días intermedios), y mide la FACF cruzada entre los dos residuos.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    rezagos : int, por defecto 14
        Mayor rezago, en días.
    componentes : int, por defecto 5
        Autofunciones de C_0 con que se hace la regresión sobre los días intermedios.

    Devuelve
    --------
    pd.Series (rezagos,)
        Un valor en [0, 1] por rezago; el primero coincide con la FACF.

    Restricciones
    -------------
    - 1 <= rezagos < T, 1 <= componentes <= G y componentes * (rezagos - 1) menor que la mitad de
      las curvas disponibles (ValueError).
    - Con pocas componentes, la parte de los días intermedios que queda fuera no se descuenta y los
      rezagos largos salen algo más altos.
    """
    Z = _centradas(X, como_dominio(tau))
    T, G = Z.shape
    _chequear_rezagos(T, rezagos)
    if not 1 <= componentes <= G:
        raise ValueError(f"componentes debe estar entre 1 y {G}.")
    if componentes * (rezagos - 1) >= (T - rezagos) / 2:
        raise ValueError("Muy pocas curvas para esos rezagos y componentes: bajar alguno.")
    V = np.linalg.svd(Z, full_matrices=False)[2][:componentes]
    xi = Z @ V.T
    out = {1: float(facf(X, tau, 1).iloc[0])}
    for h in range(2, rezagos + 1):
        medio = np.hstack([xi[h - i:T - i] for i in range(1, h)])          # días t-1 .. t-h+1
        Q = np.linalg.qr(medio)[0]
        hoy, antes = Z[h:], Z[:T - h]
        e = hoy - (Q @ (Q.T @ (hoy @ V.T))) @ V
        b = antes - (Q @ (Q.T @ (antes @ V.T))) @ V
        out[h] = float(np.linalg.norm(e.T @ b) / np.sqrt((e**2).sum() * (b**2).sum()))
    return pd.Series(out, name="fpacf").rename_axis("rezago")


# ---------------------------------------------------------------- resumen

def caracteristicas(X, tau, unidades) -> pd.Series:
    """Características de la serie que orientan el modelo.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    unidades : array-like de fechas (T,)
        Fecha de cada curva.

    Devuelve
    --------
    pd.Series
        dias, media, desviacion y asimetria de los valores; var_entre_dias (parte de la varianza
        total que es variación del nivel entre días), var_semanal y var_mensual (parte de la
        varianza de las curvas que explican el día de la semana y el mes), var_fpca_1 y
        fpca_90 (varianza de la primera autofunción y número de ellas que suma 90 %), y
        cambio_nivel (media del nivel en la segunda mitad menos la primera, en desviaciones del
        nivel).

    Restricciones
    -------------
    - Curvas sin NaN y `unidades` del largo de X (ValueError).
    - var_mensual y cambio_nivel mezclan estacionalidad anual y tendencia: con pocos años no se
      distinguen. No son pruebas de estacionariedad.
    """
    dom = como_dominio(tau)
    X = curvas(X, dom.tau.size)
    u = pd.DatetimeIndex(unidades)
    if u.size != X.shape[0]:
        raise ValueError("unidades y X deben tener el mismo largo.")
    Z = _centradas(X, dom)
    total = (Z**2).sum()
    lam = np.linalg.svd(Z, compute_uv=False) ** 2 / total
    nivel = X @ dom.w

    def explicada(grupo) -> float:
        """Parte de la varianza de las curvas que explican las medias por grupo.

        Parámetros
        ----------
        grupo : array-like (T,)
            Grupo de cada día.

        Devuelve
        --------
        float
            Proporción en [0, 1].

        Restricciones
        -------------
        - Es en muestra: con g grupos al azar vale cerca de (g - 1) / T, no cero.
        """
        M = pd.DataFrame(Z).groupby(np.asarray(grupo)).transform("mean").to_numpy()
        return float((M**2).sum() / total)

    mitad = nivel.size // 2
    valores = X.ravel()
    return pd.Series({
        "dias": X.shape[0], "media": valores.mean(), "desviacion": valores.std(),
        "asimetria": float(stats.skew(valores)),
        "var_entre_dias": nivel.var() / float(((X - nivel.mean()) ** 2 @ dom.w).mean()),
        "var_semanal": explicada(u.dayofweek), "var_mensual": explicada(u.month),
        "var_fpca_1": lam[0], "fpca_90": int(np.searchsorted(np.cumsum(lam), 0.9)) + 1,
        "cambio_nivel": (nivel[mitad:].mean() - nivel[:mitad].mean()) / nivel.std()})


def rezagos_candidatos(X, tau, rezagos: int = 14, componentes: int = 5,
                       nivel: float = 0.95) -> pd.DataFrame:
    """Rezagos cuya correlación parcial supera la banda de ruido blanco.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ.
    rezagos : int, por defecto 14
        Mayor rezago, en días.
    componentes : int, por defecto 5
        Autofunciones de la FPACF.
    nivel : float, por defecto 0.95
        Nivel de las bandas, en cada rezago por separado.

    Devuelve
    --------
    pd.DataFrame
        Una fila por rezago: pacf_nivel (del nivel ∫X_t), fpacf (de las curvas) y si cada una
        supera su banda (`escalar`, `funcional`). Las bandas van en `attrs`.

    Restricciones
    -------------
    - Las de `fpacf`.
    - Es una lista de candidatos: los rezagos se deciden por validación. Al 95 %, cerca de uno de
      cada veinte rezagos supera la banda por azar, y más entre los menores que el orden real:
      importa el tamaño, no sólo superarla.
    """
    dom = como_dominio(tau)
    p = autocorrelacion_parcial(curvas(X, dom.tau.size) @ dom.w, rezagos)[1:]
    f = fpacf(X, dom, rezagos, componentes)
    b_e = float(stats.norm.ppf((1 + nivel) / 2) / np.sqrt(len(X)))
    b_f = banda_facf(X, dom, nivel)
    t = pd.DataFrame({"pacf_nivel": p, "fpacf": f.to_numpy(), "escalar": np.abs(p) > b_e,
                      "funcional": f.to_numpy() > b_f}, index=f.index)
    t.attrs.update(banda_escalar=b_e, banda_funcional=b_f)
    return t
