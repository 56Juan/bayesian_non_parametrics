"""Evaluación rodante con ventana fija.

Para cada origen o (último día observado), cada modelo se ajusta con las `ventana` curvas
X[o - ventana + 1 : o + 1] y pronostica, iterado, o + 1 .. o + max(h). Los hiperparámetros
(d, k, alpha, suavidad, rezagos) vienen fijos en `constructores`; en cada ventana sólo se
reestiman los parámetros (media, FPCA, Psi, ...), la media semanal si `desestacionalizar` y las
bandas (cuantiles de los residuos a h pasos de la misma ventana).

Se evalúan los días inicio..T-1, con inicio = ventana + max(h) - 1: todos los h sobre los mismos
días, y ninguna ventana contiene su día objetivo ni uno posterior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.gemelas import Ingenuo, Media, T1Nivel, T2UltimoValor, T3PorPunto

__all__ = ["inicio_rodante", "pronostico_rodante", "constructores_gemelas"]


def inicio_rodante(ventana: int, horizontes) -> int:
    """Primer día evaluado: el primero que todos los h alcanzan con una ventana completa."""
    return int(ventana) + max(horizontes) - 1


def _media_semanal(W, dias) -> np.ndarray:
    """(7, G): curva media de cada día de la semana en la ventana W."""
    if np.unique(dias).size < 7:
        raise ValueError("La ventana no tiene los siete días de la semana.")
    return np.stack([W[dias == d].mean(axis=0) for d in range(7)])


def pronostico_rodante(constructores: dict, X, unidades, ventana: int = 365, horizontes=(1,),
                       nivel: float = 0.95, bandas=("puntual", "simultaneo"),
                       desestacionalizar: bool = False) -> dict:
    """{"pronosticos": {(modelo, h, banda): (pred, li, ls)}, "i_ini": inicio, "ventana"}.

    `constructores`: {nombre: función sin argumentos que devuelve el modelo sin ajustar, con
    sus hiperparámetros fijos}. Las filas de pred, li y ls son los días inicio..T-1 (las de
    `pipelines.etapas.evaluar_pronosticos`). Con `desestacionalizar`, en cada ventana se resta
    la media por día de la semana de esa ventana, se pronostica el resto y se le suma la media
    del día objetivo.
    """
    X = np.asarray(X, dtype=float)
    T, G = X.shape
    dias = pd.DatetimeIndex(unidades).dayofweek.to_numpy()
    if dias.size != T:
        raise ValueError("unidades y X deben tener el mismo largo.")
    H = sorted({int(h) for h in horizontes})
    ini = inicio_rodante(ventana, H)
    if ventana < 2 or ini >= T:
        raise ValueError(f"ventana={ventana} y h={H} no dejan días para evaluar (T={T}).")
    n = T - ini
    pron = {(nom, h, b): tuple(np.full((n, G), np.nan) for _ in range(3))
            for nom in constructores for h in H for b in bandas}
    for o in range(ini - H[-1], T - 1):
        hs = [h for h in H if ini <= o + h < T]
        if not hs:
            continue
        a = o - ventana + 1
        W = X[a:o + 1]
        mu = None
        if desestacionalizar:
            mu = _media_semanal(W, dias[a:o + 1])
            W = W - mu[dias[a:o + 1]]
        for nom, construir in constructores.items():
            m = construir().ajustar(W)
            ultimas = W[-m.m:]
            for h in hs:
                j = o + h - ini
                s = 0.0 if mu is None else mu[dias[o + h]]
                E = m.residuos(m.X_ent_, h)
                for b in bandas:
                    p, li, ls = m.intervalos(ultimas, h, nivel, b, E)
                    P, LI, LS = pron[(nom, h, b)]
                    P[j], LI[j], LS[j] = p[0] + s, li[0] + s, ls[0] + s
    return {"pronosticos": pron, "i_ini": ini, "ventana": int(ventana)}


def constructores_gemelas(gemelas: dict, dominio) -> dict:
    """{nombre: constructor} con los rezagos de las gemelas ya elegidas (las que devuelve
    `seleccionar_gemelas`): la referencia de cada una, fija para la evaluación rodante."""
    out = {}
    for nombre, g in gemelas.items():
        if isinstance(g, Media):
            out[nombre] = lambda: Media(dominio)
        elif isinstance(g, Ingenuo):
            out[nombre] = lambda e=g.estacion: Ingenuo(dominio, e)
        elif isinstance(g, (T1Nivel, T2UltimoValor, T3PorPunto)):
            out[nombre] = lambda C=type(g), r=list(g.rezagos_): C(dominio, r)
        else:
            raise TypeError(f"Gemela desconocida: {nombre} ({type(g).__name__}).")
    return out
