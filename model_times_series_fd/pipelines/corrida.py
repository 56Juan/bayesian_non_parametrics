"""Corrida simple: suavizar, ajustar FAR(p) con entrenamiento, pronosticar y evaluar.

Ajuste unico con entrenamiento (como en la tesis): nada se reestima en la prueba.
Los intervalos usan los residuos de entrenamiento del propio modelo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fit.metricas import evaluar, evaluar_ventanas
from ..models.far.far_bosq import FARp, seleccionar_far_p
from .pronostico import pronostico_modelo, referencias

__all__ = ["ajustar_far", "evaluar_corrida"]


def ajustar_far(X, i_ini: int, tau, p_max: int = 3, varianzas=(0.90, 0.95, 0.99),
                frac_val: float = 0.2, max_componentes: int | None = None):
    """Elige (rezagos, varianza) en validacion y reajusta con todo el entrenamiento.

    Se reajusta pasando `varianza` (no `componentes`): d puede cambiar; se reportan ambos.
    """
    elegido, tabla = seleccionar_far_p(X[:i_ini], tau, p_max, varianzas, frac_val,
                                       max_componentes=max_componentes)
    modelo = FARp(tau, elegido["rezagos"], varianza=elegido["varianza"],
                  max_componentes=max_componentes).ajustar(X[:i_ini])
    elegido = {**elegido, "componentes_validacion": elegido.pop("componentes"),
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
