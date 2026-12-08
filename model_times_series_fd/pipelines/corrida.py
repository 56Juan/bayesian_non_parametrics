"""Corrida simple: suavizar, ajustar FAR(p) con entrenamiento, pronosticar y evaluar.

Ajuste unico con entrenamiento (como en la tesis): nada se reestima en la prueba.
Los intervalos usan los residuos de entrenamiento del propio modelo.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ..fit.metricas import evaluar, evaluar_ventanas
from ..models.far.comun import bloques_de_validacion, validar_por_prediccion
from ..models.far.far_bosq import FARBosq
from ..utils.quadrature import como_dominio
from .pronostico import pronostico_modelo, referencias

__all__ = ["ajustar_far", "evaluar_corrida"]


def ajustar_far(X, i_ini: int, tau, p_max: int = 3, varianzas=(0.90, 0.95, 0.99),
                frac_val: float = 0.2, max_componentes: int | None = None):
    """Elige (rezagos 1..p, varianza) en validacion y reajusta con todo el entrenamiento.

    Se reajusta con la regla de varianza (no con d): d puede cambiar; se reportan ambos.
    Devuelve (modelo, elegido, {(p, varianza): RMSE_F}).
    """
    dom = como_dominio(tau)

    def construir(c):
        return FARBosq(dom, c[0], float(c[1]), max_componentes=max_componentes)

    (p, v), tabla = validar_por_prediccion(
        X[:i_ini], dom, construir, list(itertools.product(range(1, int(p_max) + 1), varianzas)),
        1, "iterado", frac_val, 1)
    a0 = bloques_de_validacion(i_ini, frac_val)[0][0]
    modelo = construir((p, v)).ajustar(X[:i_ini])
    elegido = {"rezagos": p, "varianza": v,
               "componentes_validacion": construir((p, v)).ajustar(X[:a0]).d_,
               "componentes_final": modelo.d_}
    return modelo, elegido, tabla


def evaluar_corrida(X, verdad, i_ini: int, tau, modelo, horizontes=(1, 2),
                    modos=("iterado", "directo"), nivel: float = 0.95, w: int = 30):
    """(tabla global, tabla por ventana) de FAR y referencias contra `verdad`.

    `X` alimenta los pronosticos (curvas de la base); `verdad` es la curva objetivo
    (misma grilla), comun a todas las bases para que la comparacion sea justa.
    """
    obs = np.asarray(verdad, dtype=float)[i_ini:]
    filas, vent = [], []

    def registrar(nombre, h, pred, li=None, ls=None, banda=None):
        r = evaluar(obs, pred, tau, li, ls, nivel)
        filas.append({"modelo": nombre, "h": h, "banda": banda, **r})
        v = evaluar_ventanas(obs, pred, tau, w, li, ls, paso=1, nivel=nivel)
        vent.append(v.assign(modelo=nombre, h=h, banda=banda))

    for h in horizontes:
        for modo in modos:
            for tipo in ("puntual", "simultaneo"):
                pred, li, ls = pronostico_modelo(modelo, X, i_ini, h, modo, nivel, tipo)
                registrar(f"FAR_{modo}", h, pred, li, ls, tipo)
        for nombre, pred in referencias(X, i_ini, h).items():
            registrar(nombre, h, pred)
    return pd.DataFrame(filas), pd.concat(vent, ignore_index=True)
