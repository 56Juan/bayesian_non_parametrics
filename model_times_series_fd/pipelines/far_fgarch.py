"""FAR (media) + FGARCH (varianza de sus residuos) sobre una serie de curvas, a un paso.

Protocolo (sin look-ahead):
1. Entrenamiento = unidades antes de `corte`; prueba = el resto.
2. FAR de Bosq con p elegido dentro del entrenamiento (`criterio_far`): "prediccion"
   (RMSE_F de pronostico en validacion hacia adelante, candidatos 1..p_max) o "varianza"
   (menor p cuya proporcion de varianza explicada alcanza `varianza_far`). Queda fijo.
3. Residuo e_t = Y_t - FAR(Y_{t-1}); con los de entrenamiento se elige M (`criterio_M`:
   QLIKE de validacion o, con base "fpca", proporcion de variabilidad de e^2) y se ajustan
   el FGARCH y las referencias de varianza (homocedastica, EWMA, escalar).
4. El filtro de varianza avanza con parametros fijos e informacion hasta t.
5. Banda de Y_{t+1} = FAR(Y_t) + sigma_{t+1|t} * cuantiles de eps de entrenamiento.

`base` ("bspline", "fourier", "fpca") y las `opciones` (estimador, inicio, intercepto,
maxiter) llegan a `FGARCH11`; por defecto, minimos cuadrados del paper. Devuelve todo lo
que piden los graficos de `graphics.fgarch`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..fit.metricas import evaluar
from ..models.far.far_bosq import FAR1Bosq
from ..models.garch_funcional import EWMAFuncional, FGARCH11, VarianzaConstante, ljung_box, qlike_f
from .fgarch import elegir_M, n_entrenamiento

__all__ = ["ajustar_far_fgarch"]


def ajustar_far_fgarch(Y, unidades, tau, corte, p_max: int = 8, candidatos=(4, 6, 8),
                       nivel: float = 0.95, *, criterio_far: str = "prediccion",
                       varianza_far: float = 0.95, base: str = "bspline",
                       criterio_M: str = "prediccion", varianza_M: float = 0.9,
                       **opciones) -> dict:
    Y = np.asarray(Y, dtype=float)
    unidades = pd.DatetimeIndex(unidades)
    n_ent = n_entrenamiento(unidades, corte)
    if not 20 <= n_ent < len(Y) - 1:
        raise ValueError(f"corte deja {n_ent} curvas de entrenamiento de {len(Y)}.")
    Y_ent = Y[:n_ent]

    far = FAR1Bosq(tau, criterio=criterio_far, varianza=varianza_far,
                   max_componentes=p_max).ajustar(Y_ent)
    sel = far.seleccion_
    tabla_p = (sel["errores"] if criterio_far == "prediccion"
               else {k + 1: float(v) for k, v in enumerate(sel["varianza_acumulada"])})
    pred_sig = far.predecir(Y)                          # fila t: FAR(Y_t) = pronostico de t+1
    E = np.empty_like(Y)
    E[0] = Y[0] - far.mu_
    E[1:] = Y[1:] - pred_sig[:-1]
    E_ent = E[:n_ent]

    M, tabla_M = elegir_M(E_ent, tau, candidatos, base=base, criterio=criterio_M,
                          varianza=varianza_M, **opciones)
    varianzas = {
        "homocedastica": VarianzaConstante(tau).ajustar(E_ent),
        "ewma_0.94": EWMAFuncional(tau, 0.94).ajustar(E_ent),
        "escalar": FGARCH11.forma_escalar(tau, E_ent, **opciones).ajustar(E_ent),
        "fgarch": FGARCH11.con_base(tau, base, M, E_ent, **opciones).ajustar(E_ent),
    }

    origen = np.arange(n_ent - 1, len(Y) - 1)           # objetivo t+1 en prueba
    obs, pred = Y[origen + 1], pred_sig[origen]
    bandas, filas = {}, []
    s2_un_paso = {}
    for nv, mv in varianzas.items():
        s2_un_paso[nv] = mv.varianza_en_muestra(E)      # fila t: sigma^2_{t|t-1}
        for tipo in ("puntual", "simultaneo"):
            _, lo, hi = mv.intervalos(E, 1, nivel, tipo)
            li, ls = pred + lo[origen], pred + hi[origen]
            bandas[(nv, tipo)] = (li, ls)
            filas.append({"varianza": nv, "banda": tipo, **evaluar(obs, pred, tau, li, ls, nivel)})
        filas[-1]["qlike"] = filas[-2]["qlike"] = qlike_f(E[origen + 1], s2_un_paso[nv][origen + 1], tau)

    fg = varianzas["fgarch"]
    eps = E / np.sqrt(s2_un_paso["fgarch"])
    diag = {
        "criterio_far": criterio_far, "p": far.p, "base": base, "criterio_M": criterio_M, "M": M,
        "estimador": fg.estimador, "inicio": fg.inicio, "intercepto": fg.intercepto,
        "n_ent": n_ent, "n_prueba": len(origen),
        "radio_espectral_far": far.radio_espectral(),
        "varianza_explicada_far": far.varianza_explicada(),
        "persistencia_fgarch": fg.persistencia(),
        "lyapunov_fgarch": fg.exponente_lyapunov("producto"),
        "lyapunov_hs_fgarch": fg.exponente_lyapunov("hs"),
        "frac_piso_fgarch": fg.frac_piso_,
        "convergio_fgarch": bool(fg.optim_.success),
        "lb_p_e2_ent": ljung_box(np.mean(E_ent**2, axis=1), 10)[1],
        "lb_p_eps2_ent": ljung_box(np.mean(eps[:n_ent] ** 2, axis=1), 10)[1],
        "lb_p_eps2_prueba": ljung_box(np.mean(eps[n_ent:] ** 2, axis=1), 10)[1],
    }
    return {"Y": Y, "u": unidades, "tau": tau, "n_ent": n_ent, "nivel": nivel, "base": base,
            "far": far, "tabla_p": tabla_p, "varianzas": varianzas, "tabla_M": tabla_M,
            "E": E, "eps": eps, "s2": s2_un_paso, "origen": origen, "obs": obs, "pred": pred,
            "bandas": bandas, "tabla": pd.DataFrame(filas), "diag": diag}
