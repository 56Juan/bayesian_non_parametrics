"""Evaluación rodante con ventana fija.

Para cada origen o (último día observado), cada modelo se ajusta con las `ventana` curvas
X[o - ventana + 1 : o + 1] y pronostica, iterado, o + 1 .. o + max(h). Los hiperparámetros
(d, k, alpha, suavidad, rezagos) vienen fijos en `constructores`; en cada ventana sólo se
reestiman los parámetros (media, FPCA, Psi, ...), la media semanal si `desestacionalizar` y las
bandas (cuantiles de los errores a h pasos dentro de la misma ventana).

Se evalúan los días inicio..T-1, con inicio = ventana + max(h) - 1: todos los h sobre los mismos
días, y ninguna ventana contiene su día objetivo ni uno posterior.

Funciones
---------
- `inicio_rodante(ventana, horizontes)`: calcula el primer día que todos los h alcanzan con una
  ventana completa.
- `pronostico_rodante(constructores, X, unidades, ...)`: pronostica con ventana fija, reajustando
  los modelos en cada origen.
- `constructores_gemelas(gemelas, dominio)`: arma los constructores de las gemelas con sus rezagos
  ya elegidos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .etapas import CorreccionSemanal, media_semanal
from ..models.gemelas import Ingenuo, Media, T1Nivel, T2UltimoValor, T3PorPunto

__all__ = ["inicio_rodante", "pronostico_rodante", "constructores_gemelas"]


def inicio_rodante(ventana: int, horizontes) -> int:
    """Primer día evaluado: el primero que todos los h alcanzan con una ventana completa.

    Parámetros
    ----------
    ventana : int
        Curvas de cada ajuste.
    horizontes : iterable de int
        Horizontes a evaluar.

    Devuelve
    --------
    int
        ventana + max(h) - 1, como índice de fila.

    Restricciones
    -------------
    - Al menos un horizonte; no comprueba que haya tantos días.
    """
    return int(ventana) + max(horizontes) - 1


def pronostico_rodante(constructores: dict, X, unidades, ventana: int = 365, horizontes=(1,),
                       nivel: float = 0.95, bandas=("puntual", "simultaneo"),
                       desestacionalizar: bool = False, calibracion: str = "entrenamiento",
                       opciones_calibracion: dict | None = None) -> dict:
    """Pronóstico rodante con ventana fija: cada origen reajusta los modelos.

    Los hiperparámetros están fijos; en cada ventana se reestiman la media, el operador, la media
    semanal y las bandas. Con `desestacionalizar`, en cada ventana se resta la media por día de la
    semana de esa ventana, se pronostica el resto y se le suma la media del día objetivo.

    Parámetros
    ----------
    constructores : dict[str, callable]
        {nombre: función sin argumentos que devuelve el modelo sin ajustar, con sus hiperparámetros
        fijos}.
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    ventana : int, por defecto 365
        Curvas de cada ajuste.
    horizontes : iterable de int, por defecto (1,)
        Horizontes a evaluar.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    bandas : iterable de str, por defecto ('puntual', 'simultaneo')
        Tipos de banda: "puntual" y/o "simultaneo".
    desestacionalizar : bool, por defecto False
        True resta la media semanal de cada ventana.
    calibracion : {"entrenamiento", "validacion"}, por defecto 'entrenamiento'
        Errores con que se calibran las bandas (ver `ModeloFAR.intervalos`).
    opciones_calibracion : dict o None, por defecto None
        frac_val y pliegues de `ModeloFAR.residuos_validacion`. El `pliegue` de la media semanal se
        arma solo en cada ventana.

    Devuelve
    --------
    dict
        "pronosticos" {(modelo, h, banda): (pred, li, ls)}, "i_ini" (primer día evaluado) y
        "ventana". Las filas son los días i_ini..T-1, las de
        `pipelines.etapas.evaluar_pronosticos`.

    Restricciones
    -------------
    - `unidades` y X del mismo largo, ventana >= 2 y días suficientes para evaluar (ValueError).
    - Días contiguos y sin NaN: los rezagos se cuentan en filas.
    - Los hiperparámetros deben venir de datos anteriores a la evaluación.
    - Ajusta cada modelo una vez por día evaluado, y con calibracion="validacion" otras `pliegues`
      veces: puede ser lento.
    """
    X = np.asarray(X, dtype=float)
    T, G = X.shape
    u = pd.DatetimeIndex(unidades)
    dias = u.dayofweek.to_numpy()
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
        mu, opc = None, dict(opciones_calibracion or {})
        if desestacionalizar:
            mu = media_semanal(W, dias[a:o + 1])
            if calibracion == "validacion":
                opc["pliegue"] = CorreccionSemanal(W, u[a:o + 1], ventana)
            W = W - mu[dias[a:o + 1]]
        for nom, construir in constructores.items():
            m = construir().ajustar(W)
            ultimas = W[-m.m:]
            E = m.errores_calibracion(hs, calibracion, **opc)
            for h in hs:
                j = o + h - ini
                s = 0.0 if mu is None else mu[dias[o + h]]
                for b in bandas:
                    p, li, ls = m.intervalos(ultimas, h, nivel, b, E[h], calibracion)
                    P, LI, LS = pron[(nom, h, b)]
                    P[j], LI[j], LS[j] = p[0] + s, li[0] + s, ls[0] + s
    return {"pronosticos": pron, "i_ini": ini, "ventana": int(ventana)}


def constructores_gemelas(gemelas: dict, dominio) -> dict:
    """Constructores de las gemelas con sus rezagos ya elegidos, para la evaluación rodante.

    Parámetros
    ----------
    gemelas : dict[str, ModeloFAR]
        Las que devuelve `seleccionar_gemelas`.
    dominio : Dominio
        Grilla y pesos de cuadratura.

    Devuelve
    --------
    dict[str, callable]
        {nombre: función sin argumentos que devuelve la gemela sin ajustar}.

    Restricciones
    -------------
    - TypeError si algún modelo no es una gemela conocida.
    """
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
