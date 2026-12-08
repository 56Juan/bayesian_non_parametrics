"""Evaluacion rodante: en cada origen t se reajusta con las ultimas `ventana` curvas.

Para cada origen t: ajustar FARBosq con X[t-ventana+1 .. t], pronosticar t+1..t+H, y
avanzar `paso` unidades. Nada del futuro de t entra al ajuste (media, FPCA, Psi).
Los hiperparametros (rezagos, varianza) se fijan de antemano: no se eligen con la prueba.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fit.metricas import evaluar, evaluar_ventanas
from ..models.far.far_bosq import FARBosq

__all__ = ["origenes_tramo", "pronostico_rodante", "tabla_rodante"]


def origenes_tramo(unidades, inicio, fin, ventana: int, H: int) -> np.ndarray:
    """Origenes cuyo pronostico cae en [inicio, fin]: solo esa parte de la serie se evalua.

    El primer ajuste usa las `ventana` unidades anteriores a inicio, que deben existir.
    """
    u = pd.DatetimeIndex(unidades)
    ini = pd.Timestamp(inicio, tz=u.tz)
    fin = pd.Timestamp(fin, tz=u.tz)
    objetivos = np.flatnonzero((u >= ini) & (u <= fin))
    if objetivos.size == 0:
        raise ValueError("El tramo no contiene unidades.")
    origenes = np.arange(objetivos[0] - 1, objetivos[-1] - H + 1)
    if origenes.size == 0 or origenes[0] < ventana - 1:
        raise ValueError("No hay `ventana` unidades de historia antes del inicio del tramo.")
    return origenes


def pronostico_rodante(X, tau, ventana: int, horizontes=(1, 2, 3), origenes=None,
                       rezagos=1, varianza: float = 0.95, max_componentes: int | None = None,
                       modo: str = "iterado", nivel: float = 0.95, tipo: str = "puntual",
                       fabrica=None):
    """Devuelve (por_h, diag).

    `fabrica()` devuelve un modelo sin ajustar con el contrato `ModeloFAR` (p. ej.
    FactoresPredictivos); si es None se usa FARBosq(tau, rezagos, varianza, max_componentes):
    con un rezago, Yule-Walker; con varios, MCO.

    por_h[h] = dict con 'origen', 'objetivo' (indices de fila), 'obs', 'FAR', 'li', 'ls' y
    las referencias 'media' (de la ventana), 'cero' y 'persistencia' (curva del origen).
    diag = DataFrame por reajuste con d, radio espectral y varianza explicada.
    """
    X = np.asarray(X, dtype=float)
    n, H = X.shape[0], max(horizontes)
    if origenes is None:
        origenes = range(ventana - 1, n - H)
    origenes = np.asarray(list(origenes), dtype=int)
    if origenes.size == 0 or origenes.min() < ventana - 1 or origenes.max() + H >= n:
        raise ValueError("Origenes fuera de rango para esta ventana y horizontes.")
    claves = ("FAR", "li", "ls", "media", "cero", "persistencia")
    acum = {h: {k: [] for k in claves} for h in horizontes}
    diag = []
    for t in origenes:
        tramo = X[t - ventana + 1:t + 1]
        m = (fabrica() if fabrica is not None else
             FARBosq(tau, rezagos, float(varianza), max_componentes=max_componentes)).ajustar(tramo)
        hist = tramo[-m.m:]
        for h in horizontes:
            p, li, ls = m.intervalos(hist, h, modo, nivel, tipo)
            a = acum[h]
            a["FAR"].append(p[0]); a["li"].append(li[0]); a["ls"].append(ls[0])
            a["media"].append(m.mu_); a["cero"].append(np.zeros_like(m.mu_))
            a["persistencia"].append(X[t])
        diag.append({"origen": t, "d": m.d_, "radio_espectral": m.radio_espectral(),
                     "var_explicada": m.proporcion_explicada()})
    por_h = {}
    for h, a in acum.items():
        por_h[h] = {"origen": origenes, "objetivo": origenes + h, "obs": X[origenes + h],
                    **{k: np.array(v) for k, v in a.items()}}
    return por_h, pd.DataFrame(diag)


def tabla_rodante(por_h: dict, tau, verdad=None, nivel: float = 0.95, w: int = 30):
    """(tabla global, tabla por ventana de w origenes). `verdad` (n, G) reemplaza 'obs'."""
    filas, vent = [], []
    for h, r in por_h.items():
        obs = r["obs"] if verdad is None else np.asarray(verdad)[r["objetivo"]]
        for nombre in ("FAR", "media", "cero", "persistencia"):
            li, ls = (r["li"], r["ls"]) if nombre == "FAR" else (None, None)
            filas.append({"modelo": nombre, "h": h, **evaluar(obs, r[nombre], tau, li, ls, nivel)})
            if w <= len(obs):
                v = evaluar_ventanas(obs, r[nombre], tau, w, li, ls, nivel=nivel)
                vent.append(v.assign(modelo=nombre, h=h))
    return pd.DataFrame(filas), (pd.concat(vent, ignore_index=True) if vent else pd.DataFrame())
