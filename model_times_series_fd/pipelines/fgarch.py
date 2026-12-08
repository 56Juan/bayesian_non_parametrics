"""Evaluacion del FGARCH(1,1) y FGARCH-X contra referencias de varianza, sin look-ahead.

1. Curvas del tramo; entrenamiento = unidades antes de `corte`, prueba = el resto.
2. M (funciones de la base) se elige sólo con el entrenamiento, por separado con y sin
   exogena, con uno de dos criterios (`criterio_M`):
     "prediccion"  menor QLIKE de la varianza a un paso en el ultimo `frac_val` del
                   entrenamiento (la base FPCA, si la hay, se calcula sin ese tramo);
     "varianza"    base "fpca": menor M cuyas autofunciones de D_n explican `varianza_M`
                   de la variabilidad de y^2 (propuesta del paper).
3. Parametros y cuantiles de eps quedan fijos; el filtro avanza con informacion hasta t
   (la exogena entra rezagada: Z_t informa sigma^2_{t+1}).
4. Pronostico de la curva t+h desde t; metricas sobre la prueba.

`base` ("bspline", "fourier", "fpca") y las `opciones` (estimador, inicio, intercepto,
maxiter) llegan tal cual a `FGARCH11`; por defecto, minimos cuadrados del paper.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..fit.metricas import mpiw, picp, picp_simultaneo, winkler
from ..models.garch_funcional import (EWMAFuncional, FGARCH11, VarianzaConstante,
                                      autofunciones_cuadrados,
                                      componentes_por_varianza_cuadrados, ljung_box, qlike_f)
from ..utils.quadrature import como_dominio

__all__ = ["CRITERIOS_M", "CANDIDATOS_M", "n_entrenamiento", "elegir_M", "evaluar_fgarch", "evaluar_far_fgarch",
           "far_bosq_medias"]

CRITERIOS_M = ("prediccion", "varianza")
# M por defecto segun la base; Fourier exige M impar
CANDIDATOS_M = {"bspline": (4, 6, 8), "fpca": (4, 6, 8), "fourier": (3, 5, 7)}


def n_entrenamiento(unidades, corte) -> int:
    """Curvas con fecha anterior a `corte` (cadena, ingenua o con zona; hereda la de `unidades`)."""
    unidades = pd.DatetimeIndex(unidades)
    corte = pd.Timestamp(corte)
    if corte.tz is None and unidades.tz is not None:
        corte = corte.tz_localize(unidades.tz)
    elif corte.tz is not None and unidades.tz is None:
        corte = corte.tz_convert("UTC").tz_localize(None)
    return int(np.searchsorted(unidades, corte))


def _nombre(base: str, M: int, exogena: bool = False) -> str:
    sufijo = f"M{M}" if base == "bspline" else f"{base}_M{M}"
    return f"fgarch_x_{sufijo}" if exogena else f"fgarch_{sufijo}"


def elegir_M(Y_ent, tau, candidatos=None, frac_val: float = 0.2, Z_ent=None, *,
             base: str = "bspline", criterio: str = "prediccion", varianza: float = 0.9,
             **opciones) -> tuple[int, dict]:
    """(M, tabla) con el entrenamiento solamente.

    "prediccion": tabla {M: QLIKE de validacion}; los M no ajustables se saltan.
    "varianza":   tabla {k: proporcion acumulada de D_n}, M tope = max(candidatos).
    candidatos = None usa CANDIDATOS_M[base].
    """
    if criterio not in CRITERIOS_M:
        raise ValueError(f"criterio debe ser uno de {CRITERIOS_M}; recibido {criterio!r}.")
    if candidatos is None:
        candidatos = CANDIDATOS_M.get(base, (4, 6, 8))
    Y_ent = np.asarray(Y_ent, dtype=float)
    if criterio == "varianza":
        if base != "fpca":
            raise ValueError("criterio='varianza' pide base='fpca' (autofunciones de D_n).")
        if Z_ent is not None:
            raise ValueError("El FGARCH-X exige una base no negativa; 'fpca' tiene signos.")
        _, lam = autofunciones_cuadrados(Y_ent, como_dominio(tau).w)
        tope = int(max(candidatos))
        M, acum = componentes_por_varianza_cuadrados(lam, varianza, tope)
        return M, {k: float(acum[k - 1]) for k in range(1, min(tope, acum.size) + 1)}

    n0 = int(round((1 - frac_val) * len(Y_ent)))
    x = Z_ent is not None
    tabla, ultimo = {}, None
    for M in candidatos:
        try:
            with warnings.catch_warnings():              # el QLIKE de validacion juzga cada candidato
                warnings.simplefilter("ignore")
                m = FGARCH11.con_base(tau, base, M, Y_ent[:n0], exogena=x, **opciones)
                m.ajustar(Y_ent[:n0], None if not x else Z_ent[:n0])
        except ValueError as e:
            ultimo = e
            continue
        S2 = m.pronostico_varianza(Y_ent, 1, Z_ent)[n0 - 1:-1]
        tabla[M] = qlike_f(Y_ent[n0:], S2, tau)
    if not tabla:
        raise ValueError(f"Ningun M de {tuple(candidatos)} es ajustable: {ultimo}")
    return min(tabla, key=tabla.get), tabla


def evaluar_fgarch(Y, unidades, tau, corte, Z=None, horizontes=(1, 5), nivel: float = 0.95,
                   candidatos=None, *, base: str = "bspline", criterio_M: str = "prediccion",
                   varianza_M: float = 0.9, **opciones) -> dict:
    Y = np.asarray(Y, dtype=float)
    n_ent = n_entrenamiento(unidades, corte)
    Y_ent = Y[:n_ent]
    Z_ent = None if Z is None else np.asarray(Z, dtype=float)[:n_ent]
    elegir = dict(base=base, criterio=criterio_M, varianza=varianza_M, **opciones)
    M, tabla_M = elegir_M(Y_ent, tau, candidatos, **elegir)
    modelos = {
        "constante": VarianzaConstante(tau).ajustar(Y_ent),
        "ewma_0.94": EWMAFuncional(tau, 0.94).ajustar(Y_ent),
        "escalar": FGARCH11.forma_escalar(tau, Y_ent, **opciones).ajustar(Y_ent),
        _nombre(base, M): FGARCH11.con_base(tau, base, M, Y_ent, **opciones).ajustar(Y_ent),
    }
    tablas_M = {"fgarch": tabla_M}
    if Z is not None:
        Mx, tablas_M["fgarch_x"] = elegir_M(Y_ent, tau, candidatos, Z_ent=Z_ent, **elegir)
        modelos["escalar_x"] = FGARCH11.forma_escalar(tau, Y_ent, exogena=True,
                                                      **opciones).ajustar(Y_ent, Z_ent)
        modelos[_nombre(base, Mx, True)] = FGARCH11.con_base(
            tau, base, Mx, Y_ent, exogena=True, **opciones).ajustar(Y_ent, Z_ent)
    filas = []
    for h in horizontes:
        origen = np.arange(n_ent - 1, len(Y) - h)          # pronostica t+h, objetivo en prueba
        obs = Y[origen + h]
        for nombre, m in modelos.items():
            S2 = m.pronostico_varianza(Y, h, Z)[origen]
            _, li, ls = m.intervalos(Y, h, nivel, "puntual", Z)
            _, lis, lss = m.intervalos(Y, h, nivel, "simultaneo", Z)
            E = obs / np.sqrt(S2)
            filas.append({
                "h": h, "modelo": nombre, "n": len(origen),
                "qlike": qlike_f(obs, S2, tau),
                "rmse_var": float(np.sqrt(np.mean(((obs**2 - S2) ** 2)))),
                "picp": picp(obs, li[origen], ls[origen]),
                "picp_simultaneo": picp_simultaneo(obs, lis[origen], lss[origen]),
                "mpiw": mpiw(li[origen], ls[origen], tau),
                "winkler": winkler(obs, li[origen], ls[origen], tau, nivel),
                "lb_p_eps2": ljung_box(np.mean(E**2, axis=1), 10)[1] if h == 1 else np.nan,
            })
    diag = {n: {"persistencia": round(m.persistencia(), 4),
                "lyapunov": round(m.exponente_lyapunov("producto"), 4),
                "lyapunov_hs": round(m.exponente_lyapunov("hs"), 4), "n_param": m.n_parametros(),
                "objetivo_ent": float(m.objetivo_), "frac_piso": round(m.frac_piso_, 4),
                "convergio": bool(m.optim_.success),
                **({"C_suma": float(m.C_.sum())} if m.exogena else {})}
            for n, m in modelos.items() if isinstance(m, FGARCH11)}
    return {"tabla": pd.DataFrame(filas), "M": M, "tablas_M": tablas_M, "modelos": modelos,
            "diag": diag, "n_ent": n_ent, "base": base,
            "lb_p_y2_ent": ljung_box(np.mean(Y_ent**2, axis=1), 10)[1]}


def far_bosq_medias(Y_ent, tau, criterio_far: str = "prediccion", varianza_far: float = 0.95,
                    p_max: int = 8):
    """FAR(1) de Bosq ajustado con `Y_ent`; d por "prediccion" (candidatos 1..p_max) o por
    "varianza" (proporcion `varianza_far`, tope p_max)."""
    from ..models.far.far_bosq import FARBosq
    if criterio_far not in ("prediccion", "varianza"):
        raise ValueError("criterio_far debe ser 'prediccion' o 'varianza'.")
    componentes = "prediccion" if criterio_far == "prediccion" else float(varianza_far)
    return FARBosq(tau, 1, componentes, max_componentes=p_max).ajustar(Y_ent)


def _medias(Y_ent, tau, p_max: int = 8, criterio_far: str = "prediccion",
            varianza_far: float = 0.95):
    """Modelos de media ajustados con entrenamiento: cero, FAR de Bosq y FAR de KO.

    El FAR de Bosq fija sus componentes por `criterio_far`: "prediccion" (RMSE_F en
    validacion hacia adelante, candidatos 1..p_max) o "varianza" (proporcion explicada).
    """
    from ..models.far.far_ko import FactoresPredictivos, seleccionar_factores
    bosq = far_bosq_medias(Y_ent, tau, criterio_far, varianza_far, p_max)
    hp, _ = seleccionar_factores(Y_ent, tau)
    return ({"cero": None, "FAR_Bosq": bosq,
             "FAR_KO": FactoresPredictivos(tau, hp["k"], hp["alpha"]).ajustar(Y_ent)},
            {"FAR_Bosq": {"p": bosq.d_, "criterio": criterio_far},
             "FAR_KO": {"k": hp["k"], "alpha": hp["alpha"]}})


def evaluar_far_fgarch(Y, unidades, tau, corte, nivel: float = 0.95,
                       candidatos=None, *, p_max: int = 8, criterio_far: str = "prediccion",
                       varianza_far: float = 0.95, base: str = "bspline",
                       criterio_M: str = "prediccion", varianza_M: float = 0.9,
                       **opciones) -> dict:
    """Media (cero / FAR Bosq / FAR KO) + varianza sobre sus residuos, a un paso.

    Residuo e_t = Y_t - pronostico de Y_t desde Y_{t-1} con la media fija de entrenamiento.
    Los modelos de varianza se ajustan con los residuos de entrenamiento y filtran los de
    prueba con informacion hasta t. Banda = media + sigma_{t+1|t} * cuantiles de eps.
    Las 10 metricas con `fit.metricas.evaluar`, banda puntual y simultanea.
    """
    from ..fit.metricas import evaluar
    Y = np.asarray(Y, dtype=float)
    n_ent = n_entrenamiento(unidades, corte)
    medias, hiper = _medias(Y[:n_ent], tau, p_max, criterio_far, varianza_far)
    origen = np.arange(n_ent - 1, len(Y) - 1)
    obs = Y[origen + 1]
    filas = []
    for nm, media in medias.items():
        pred_all = np.zeros_like(Y) if media is None else media.predecir(Y)   # fila t -> t+1
        E = Y.copy()
        E[1:] = Y[1:] - pred_all[:-1]
        if media is not None:
            E[0] = Y[0] - media.mu_
        E_ent = E[:n_ent]
        M, _ = elegir_M(E_ent, tau, candidatos, base=base, criterio=criterio_M,
                        varianza=varianza_M, **opciones)
        hiper.setdefault(nm, {}).update({"M_fgarch": M, "base_fgarch": base})
        varianzas = {"homocedastica": VarianzaConstante(tau).ajustar(E_ent),
                     "ewma_0.94": EWMAFuncional(tau, 0.94).ajustar(E_ent),
                     "escalar": FGARCH11.forma_escalar(tau, E_ent, **opciones).ajustar(E_ent),
                     _nombre(base, M): FGARCH11.con_base(tau, base, M, E_ent,
                                                         **opciones).ajustar(E_ent)}
        pred = pred_all[origen]
        for nv, mv in varianzas.items():
            for tipo in ("puntual", "simultaneo"):
                _, lo, hi = mv.intervalos(E, 1, nivel, tipo)
                r = evaluar(obs, pred, tau, pred + lo[origen], pred + hi[origen], nivel)
                filas.append({"media": nm, "varianza": nv, "banda": tipo, **r})
    return {"tabla": pd.DataFrame(filas), "hiper": hiper, "n_ent": n_ent, "n_prueba": len(origen)}
