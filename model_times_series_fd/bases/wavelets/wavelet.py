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
    """(g, h): filtros de escala y de wavelet con la convencion de R `wavelets`."""
    if familia not in FAMILIAS:
        raise ValueError(f"familia desconocida: {familia!r}; opciones: {sorted(FAMILIAS)}.")
    nombre, cual = FAMILIAS[familia]
    g = np.asarray(getattr(pywt.Wavelet(nombre), cual), dtype=float)
    h = (-1.0) ** np.arange(g.size) * g[::-1]
    return g, h


def _nivel(V, g, h):
    """Un paso de la piramide sobre las columnas de V (M, n)."""
    M = V.shape[0]
    t = np.arange(M // 2)
    idx = (2 * t[:, None] + 1 - np.arange(g.size)[None, :]) % M      # (M/2, L)
    return np.einsum("l,tln->tn", h, V[idx]), np.einsum("l,tln->tn", g, V[idx])


def transformada(X, familia: str, nivel: int) -> list[np.ndarray]:
    """DWT periodica de las columnas de X (G, n): [V_J, W_J, ..., W_1]."""
    g, h = filtro(familia)
    V = np.asarray(X, dtype=float)
    W = []
    for _ in range(nivel):
        Wj, V = _nivel(V, g, h)
        W.append(Wj)
    return [V] + W[::-1]


class BaseWavelet(Suavizador):
    """Wavelet periodica en la grilla. Atributos: `familia`, `nombre_pywt`, `nivel`,
    `g`, `h`, `escala`, `bloques_` (etiqueta V_J/W_j de cada columna), `cortes_` (K validos)."""

    nombre = "wavelet"

    def __init__(self, tau, familia: str = "la8", nivel: int = 3, K: int | None = None,
                 pesos_tau=None):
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
            raise ValueError(f"K debe ser uno de {self.cortes_} (truncacion por niveles).")
        self.familia, self.nivel, self.T_ = familia, nivel, T
        self.nombre_pywt = FAMILIAS[familia][0]
        self.g, self.h = filtro(familia)
        self.bloques_ = np.repeat(etiquetas, [b.shape[0] for b in bloques])[:K]
        w = como_dominio(tau, pesos_tau).w
        self.escala = 1 / np.sqrt(np.median(w))
        super().__init__(tau, self.escala * T[:K].T, pesos_tau)
