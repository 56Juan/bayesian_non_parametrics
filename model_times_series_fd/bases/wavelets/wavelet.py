"""Base de wavelets ortonormales con borde periodico, como `wavelets::dwt(..., boundary="periodic")`.

La transformada sigue a Percival y Walden (paquete R `wavelets`, version 0.3.0.2): en cada
nivel, con V de largo M,
    W_t = sum_l h_l V[(2t + 1 - l) mod M],   V_t = sum_l g_l V[(2t + 1 - l) mod M],
con g el filtro de escala y h_l = (-1)^l g_{L-1-l}. Los filtros salen de PyWavelets; la
tabla `FAMILIAS` da el nombre equivalente y si el filtro de R es `rec_lo` o `dec_lo`.
c6 (coif1) difiere del de R en 3.4e-7: R trae un coeficiente con un error de redondeo.

Coeficientes en orden de grueso a fino: V_J, W_J, W_{J-1}, ..., W_1 (los de R, con W
invertido). Phi = T^T / sqrt(mediana(w)), con T la matriz (ortogonal) de la transformada y w
los pesos normalizados (como el pipeline R): con los trapezoidales de una grilla regular la
escala es sqrt(G - 1) y Phi^T W Phi = I salvo por los dos puntos de borde de peso 1/2; con
pesos uniformes, sqrt(G) y Phi^T W Phi = I exacta. La truncacion es lineal por niveles:
K vale G / 2^J (solo aproximacion), G / 2^(J-1) (mas W_J), ..., G.

Funciones
---------
- `filtro(familia)`: devuelve los filtros de escala y de wavelet con la convención de R `wavelets`.
- `transformada(X, familia, nivel)`: calcula la transformada wavelet discreta periódica de las
  columnas de X.

Clases
------
- `BaseWavelet`: wavelets ortonormales con borde periódico, evaluadas en la grilla; hereda los
  métodos de `Suavizador`.
"""

from __future__ import annotations

import numpy as np
import pywt

from ...utils.quadrature import como_dominio
from ..suavizado import Suavizador

__all__ = ["BaseWavelet", "FAMILIAS", "filtro"]

# nombre en R `wavelets` -> (nombre en PyWavelets, filtro de escala de R)
FAMILIAS = {"haar": ("haar", "rec_lo")}
FAMILIAS |= {f"d{2 * m}": (f"db{m}", "rec_lo") for m in range(2, 11)}
FAMILIAS |= {f"la{2 * m}": (f"sym{m}", "dec_lo" if m % 2 == 0 else "rec_lo") for m in range(4, 11)}
FAMILIAS |= {f"c{6 * m}": (f"coif{m}", "dec_lo") for m in range(1, 6)}


def filtro(familia: str) -> tuple[np.ndarray, np.ndarray]:
    """Filtros de escala y de wavelet con la convención de R `wavelets`.

    Parámetros
    ----------
    familia : str
        Nombre de la familia en R: "haar", "d4", "la8", "c6", ... (claves de `FAMILIAS`).

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (g, h): filtro de escala y de wavelet, ambos de largo L.

    Restricciones
    -------------
    - ValueError si `familia` no está en `FAMILIAS`.
    """
    if familia not in FAMILIAS:
        raise ValueError(f"familia desconocida: {familia!r}; opciones: {sorted(FAMILIAS)}.")
    nombre, cual = FAMILIAS[familia]
    g = np.asarray(getattr(pywt.Wavelet(nombre), cual), dtype=float)
    h = (-1.0) ** np.arange(g.size) * g[::-1]
    return g, h


def _nivel(V, g, h):
    """Un paso de la pirámide sobre las columnas de V.

    Parámetros
    ----------
    V : np.ndarray (M, n)
        Coeficientes de escala del nivel anterior, una señal por columna.
    g : np.ndarray (L,)
        Filtro de escala.
    h : np.ndarray (L,)
        Filtro de wavelet.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (W, V) del nivel siguiente, cada uno (M / 2, n).

    Restricciones
    -------------
    - M debe ser par; no se valida. El borde es periódico.
    """
    M = V.shape[0]
    t = np.arange(M // 2)
    idx = (2 * t[:, None] + 1 - np.arange(g.size)[None, :]) % M      # (M/2, L)
    return np.einsum("l,tln->tn", h, V[idx]), np.einsum("l,tln->tn", g, V[idx])


def transformada(X, familia: str, nivel: int) -> list[np.ndarray]:
    """Transformada wavelet discreta periódica de las columnas de X.

    Parámetros
    ----------
    X : array-like (G, n)
        Señales, una por columna (al revés que las curvas del paquete).
    familia : str
        Familia de `FAMILIAS`.
    nivel : int
        Número de niveles J.

    Devuelve
    --------
    list[np.ndarray]
        [V_J, W_J, ..., W_1], de grueso a fino; en total, G filas.

    Restricciones
    -------------
    - G debe ser divisible por 2^nivel; aquí no se valida (lo hace `BaseWavelet`).
    - ValueError si la familia no existe.
    """
    g, h = filtro(familia)
    V = np.asarray(X, dtype=float)
    W = []
    for _ in range(nivel):
        Wj, V = _nivel(V, g, h)
        W.append(Wj)
    return [V] + W[::-1]


class BaseWavelet(Suavizador):
    """Base de wavelets ortonormales con borde periódico, evaluada en la grilla.

    Local en tiempo y en escala. La truncación es lineal por niveles: K sólo puede cortar entre
    niveles. El ajuste es el de `Suavizador`.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    familia : str, por defecto 'la8'
        Familia de `FAMILIAS` (nombres de R).
    nivel : int, por defecto 3
        Número de niveles J de la transformada.
    K : int o None, por defecto None
        Funciones que se conservan, de grueso a fino; None usa las G.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    familia, nombre_pywt : str
        Nombre de la familia en R y en PyWavelets.
    nivel : int
        Número de niveles.
    g, h : np.ndarray (L,)
        Filtros de escala y de wavelet.
    T_ : np.ndarray (G, G)
        Matriz ortogonal de la transformada completa.
    escala : float
        Factor que lleva las filas de `T_` a norma L2 uno.
    bloques_ : np.ndarray (K,)
        Etiqueta V_J o W_j de cada columna.
    cortes_ : list[int]
        Valores válidos de K.

    Restricciones
    -------------
    - `nivel` >= 1 y G divisible por 2^nivel (ValueError).
    - K debe ser uno de `cortes_` (ValueError).
    - Supone una grilla regular; con pesos trapezoidales la ortonormalidad falla sólo en los dos
      puntos de borde.
    """

    nombre = "wavelet"

    def __init__(self, tau, familia: str = "la8", nivel: int = 3, K: int | None = None,
                 pesos_tau=None):
        """Arma la matriz de la transformada, la trunca en K y la escala.

        Parámetros
        ----------
        Los de la clase (ver `BaseWavelet`).

        Restricciones
        -------------
        - ValueError si G no es divisible por 2^nivel, si K no es un corte válido o si la familia
          no existe.
        """
        t = np.asarray(getattr(tau, "tau", tau), dtype=float)
        G = t.size
        if nivel < 1 or G % 2**nivel:
            raise ValueError(f"G = {G} debe ser divisible por 2^nivel = {2**nivel}.")
        bloques = transformada(np.eye(G), familia, nivel)
        T = np.vstack(bloques)                          # (G, G), ortogonal
        etiquetas = [f"V{nivel}"] + [f"W{j}" for j in range(nivel, 0, -1)]
        self.cortes_ = list(np.cumsum([b.shape[0] for b in bloques]))
        K = G if K is None else K
        if K not in self.cortes_:
            raise ValueError(f"wavelet: K = {K} no sirve; debe ser uno de {[int(k) for k in self.cortes_]}.")
        self.familia, self.nivel, self.T_ = familia, nivel, T
        self.nombre_pywt = FAMILIAS[familia][0]
        self.g, self.h = filtro(familia)
        self.bloques_ = np.repeat(etiquetas, [b.shape[0] for b in bloques])[:K]
        w = como_dominio(tau, pesos_tau).w
        self.escala = 1 / np.sqrt(np.median(w))
        super().__init__(tau, self.escala * T[:K].T, pesos_tau)
