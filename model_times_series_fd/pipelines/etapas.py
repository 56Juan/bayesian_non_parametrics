"""Etapas comunes de los notebooks por metodología FAR.

Cada notebook: 1 parámetros (`guardar_configuracion`), 2 datos y partición
(`datos.conjuntos`), 3 base y representación (`comparar_bases`, `representar`),
4 entrenamiento (en el notebook, con su método; aquí `estacionalidad_semanal`) y
5 evaluación (`evaluar_modelos`, `resumen_por_horizonte`, `pruebas_dm`,
`resumen_principal`, `ljung_box_residuos`; sensibilidad sin días atípicos con `sin_atipicos`
y `subconjunto`). Todo lo que se estima usa sólo las filas < i_ini.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..bases.bsplines import BaseBSpline
from ..bases.fourier import BaseFourier
from ..bases.fpca import BaseFPCA
from ..bases.suavizado import elegir_K
from ..fit.metricas import evaluar, evaluar_ventanas
from ..fit.pruebas import diebold_mariano, ljung_box
from ..utils.quadrature import como_dominio
from .pronostico import pronostico_modelo

__all__ = ["guardar_configuracion", "construir_base", "comparar_bases", "representar",
           "estacionalidad_semanal", "evaluar_modelos", "unir_evaluaciones",
           "resumen_por_horizonte", "pruebas_dm", "resumen_principal", "sin_atipicos",
           "subconjunto", "ljung_box_residuos"]

BASES = ("bspline", "fourier", "fpca")


# ---------------------------------------------------------------- 1. parámetros

def _a_json(v):
    if isinstance(v, dict):
        return {str(k): _a_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_a_json(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def guardar_configuracion(cfg: dict, ruta) -> Path:
    """Escribe `cfg` como JSON (tuplas a listas; fechas y rutas a texto)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(_a_json(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


# ---------------------------------------------------------------- 3. base

def construir_base(base: str, tau, K: int, X_ent=None, pesos_tau=None):
    """Suavizador de `base` con K funciones; la FPCA se ajusta con `X_ent`."""
    dom = como_dominio(tau, pesos_tau)
    if base == "bspline":
        return BaseBSpline(dom, K)
    if base == "fourier":
        return BaseFourier(dom, K)
    if base == "fpca":
        if X_ent is None:
            raise ValueError("La FPCA necesita las curvas de entrenamiento.")
        return BaseFPCA(dom, K).ajustar(X_ent)
    raise ValueError(f"base debe ser una de {BASES}; recibido {base!r}.")


def comparar_bases(X_ent, tau, Ks, bases=BASES, X_eval=None, pesos_tau=None) -> pd.DataFrame:
    """Error de reconstrucción según K: L2 (raíz del promedio de ||x - x̂||²), L∞ medio y
    máximo, más el GCV (B-splines, Fourier) o la varianza explicada (FPCA).

    Las bases y la FPCA salen de `X_ent`; el error se mide en `X_eval` (por defecto X_ent).
    Los K inválidos para una base (Fourier par, B-spline con K < 4) se saltan.
    """
    dom = como_dominio(tau, pesos_tau)
    X_ent = np.asarray(X_ent, dtype=float)
    X_eval = X_ent if X_eval is None else np.asarray(X_eval, dtype=float)
    filas = []
    for base in bases:
        for K in Ks:
            try:
                b = construir_base(base, dom, int(K), X_ent)
            except ValueError:
                continue
            R = np.abs(X_eval - b.suavizar(X_eval))
            fila = {"base": base, "K": int(K),
                    "error_l2": float(np.sqrt(np.mean(R**2 @ dom.w))),
                    "error_linf_medio": float(R.max(axis=1).mean()),
                    "error_linf_max": float(R.max())}
            if base == "fpca":
                fila["varianza_explicada"] = float(b.proporcion_varianza()[int(K) - 1])
            else:
                fila["gcv"] = b.gcv(X_ent)
            filas.append(fila)
    return pd.DataFrame(filas)


def representar(X, tau, i_ini: int, base: str | None = "bspline", K: int | None = None,
                candidatos=None, varianza: float = 0.99, pesos_tau=None):
    """(X representada, info). K se elige con las filas < i_ini: GCV en B-splines y Fourier
    (candidatos por defecto hasta G // 2), varianza explicada >= `varianza` en FPCA.
    Cada curva se proyecta con sus propios puntos; base=None deja X como está."""
    X = np.asarray(X, dtype=float)
    if base is None:
        return X.copy(), {"base": None, "K": None}
    dom = como_dominio(tau, pesos_tau)
    X_ent, G = X[:i_ini], X.shape[1]
    tabla = None
    if K is None and base == "fpca":
        prop = BaseFPCA(dom, 1).ajustar(X_ent).proporcion_varianza()
        K = int(np.searchsorted(prop, varianza - 1e-12) + 1)
        tabla = {k + 1: float(v) for k, v in enumerate(prop)}
    elif K is None:
        if candidatos is None:
            candidatos = range(4, G // 2 + 1) if base == "bspline" else range(3, G // 2 + 1, 2)
        K, tabla = elegir_K(X_ent, lambda k: construir_base(base, dom, k), candidatos)
    b = construir_base(base, dom, int(K), X_ent)
    return b.suavizar(X), {"base": base, "K": int(K), "criterio": tabla,
                           "error_l2_entrenamiento": b.error_l2(X_ent), "suavizador": b}


# ---------------------------------------------------------------- 4. entrenamiento

def estacionalidad_semanal(X, unidades, i_ini: int) -> np.ndarray:
    """(T, G): a cada fila, la curva media de entrenamiento de su día de la semana."""
    X = np.asarray(X, dtype=float)
    dia = pd.DatetimeIndex(unidades).dayofweek.to_numpy()
    if dia.size != X.shape[0]:
        raise ValueError("unidades y X deben tener el mismo largo.")
    mu = np.stack([X[:i_ini][dia[:i_ini] == d].mean(axis=0) for d in range(7)])
    return mu[dia]


# ---------------------------------------------------------------- 5. evaluación

def evaluar_modelos(modelos: dict, X, i_ini: int, tau, horizontes=(1,),
                    modos=("iterado", "directo"), nivel: float = 0.95, w: int | None = 30,
                    estacional=None, bandas=("puntual", "simultaneo"), pesos_tau=None) -> dict:
    """Pronóstico de la prueba (filas i_ini..T-1) con cada modelo ya ajustado y sus métricas.

    `modelos`: {nombre: modelo con el contrato ModeloFAR, ajustado con las filas < i_ini}.
    Con `estacional` (T, G) los modelos se ajustaron sobre X - estacional: se pronostica
    esa serie y se le suma `estacional` antes de evaluar contra X. Un modelo con atributo
    `modos` (las gemelas) sólo se evalúa en esos modos; a h = 1 el directo coincide con el
    iterado y no se repite. Las bandas son cuantiles de los residuos de entrenamiento a
    cada h (`ModeloFAR.intervalos`).

    Devuelve {"tabla": métricas globales por (modelo, h, modo, banda), "ventanas": métricas
    en ventanas móviles de w días (None si w es None), "perdidas": {(modelo, h, modo):
    ||e_t||² por día}, "pronosticos": {(modelo, h, modo, banda): (pred, li, ls)},
    "obs": X[i_ini:], "i_ini": i_ini}.
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    S = np.zeros_like(X) if estacional is None else np.asarray(estacional, dtype=float)
    if S.shape != X.shape:
        raise ValueError("estacional debe tener la forma de X.")
    Z, obs, s_p = X - S, X[i_ini:], S[i_ini:]
    filas, vent, perdidas, pron = [], [], {}, {}
    for nombre, mod in modelos.items():
        for h in horizontes:
            for modo in modos:
                if modo not in getattr(mod, "modos", modos) or (h == 1 and modo == "directo"):
                    continue
                for banda in bandas:
                    pred, li, ls = pronostico_modelo(mod, Z, i_ini, h, modo, nivel, banda)
                    pred, li, ls = pred + s_p, li + s_p, ls + s_p
                    clave = {"modelo": nombre, "h": h, "modo": modo, "banda": banda}
                    filas.append({**clave, **evaluar(obs, pred, dom, li, ls, nivel)})
                    if w:
                        vent.append(evaluar_ventanas(obs, pred, dom, w, li, ls, nivel=nivel)
                                    .assign(**clave))
                    pron[(nombre, h, modo, banda)] = (pred, li, ls)
                perdidas[(nombre, h, modo)] = (obs - pred) ** 2 @ dom.w
    return {"tabla": pd.DataFrame(filas),
            "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
            "perdidas": perdidas, "pronosticos": pron, "obs": obs, "i_ini": i_ini}


def unir_evaluaciones(*evs) -> dict:
    """Junta evaluaciones de la misma prueba (p. ej. con y sin `estacional`)."""
    if any(not np.array_equal(e["obs"], evs[0]["obs"]) for e in evs):
        raise ValueError("Las evaluaciones no comparten la prueba.")
    vent = [e["ventanas"] for e in evs if e["ventanas"] is not None]
    return {"tabla": pd.concat([e["tabla"] for e in evs], ignore_index=True),
            "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
            "perdidas": {k: v for e in evs for k, v in e["perdidas"].items()},
            "pronosticos": {k: v for e in evs for k, v in e["pronosticos"].items()},
            "obs": evs[0]["obs"], "i_ini": evs[0]["i_ini"]}


def resumen_por_horizonte(ev: dict, metricas=("rmse_f", "mae_f", "winkler", "picp", "mpiw"),
                          banda: str = "puntual", relativo_a: str | None = "persistencia",
                          relativas=("rmse_f", "winkler")) -> pd.DataFrame:
    """Métricas por (h, modelo, modo) en una banda, con `relativas` divididas por las de
    `relativo_a` en el mismo h (< 1: mejor que esa referencia)."""
    t = ev["tabla"][ev["tabla"]["banda"] == banda]
    r = t.set_index(["h", "modelo", "modo"])[list(metricas)].sort_index()
    if relativo_a is not None:
        ref = t[t["modelo"] == relativo_a].groupby("h")[list(relativas)].first()
        for m in relativas:
            r[f"{m}/{relativo_a}"] = r[m] / ref[m].reindex(r.index.get_level_values("h")).to_numpy()
    return r


def pruebas_dm(ev: dict, modelo: str, rivales=None, nucleo: str = "uniforme") -> pd.DataFrame:
    """Diebold-Mariano (HLN) de `modelo` contra cada rival, por h y modo, sobre ||e_t||².

    El rival se toma en el mismo modo o, si sólo tiene uno (gemelas), en ese.
    dm < 0: `modelo` tiene menor pérdida; perdida_rel = media(modelo) / media(rival) - 1.
    """
    P = ev["perdidas"]
    modos_de = {}
    for nom, h, modo in P:
        modos_de.setdefault((nom, h), set()).add(modo)
    filas = []
    for (nom, h, modo), L in P.items():
        if nom != modelo:
            continue
        for (riv, h2, modo2), L2 in P.items():
            if riv == modelo or h2 != h or (rivales is not None and riv not in rivales):
                continue
            if modo2 != modo and len(modos_de[(riv, h)]) > 1:
                continue
            est, p = diebold_mariano(L, L2, h, nucleo)
            filas.append({"modelo": modelo, "h": h, "modo": modo, "rival": riv,
                          "modo_rival": modo2, "n": L.size, "dm": est, "p_valor": p,
                          "perdida_rel": float(L.mean() / L2.mean() - 1)})
    return pd.DataFrame(filas)


def resumen_principal(ev: dict, principal: str, gemelas: str = r"^T\d", banda: str = "puntual",
                      nucleo: str = "uniforme") -> pd.DataFrame:
    """Una fila por (h, modo) del `principal`: RMSE_F y RMSE_F / persistencia, la mejor gemela
    (modelos cuyo nombre calza con `gemelas`) elegida en la prueba, por lo que es un rival
    conservador, Diebold-Mariano contra ella y PICP, MPIW y Winkler de la `banda`."""
    t = ev["tabla"][ev["tabla"]["banda"] == banda]
    filas = []
    for h, th in t.groupby("h"):
        th = th.set_index(["modelo", "modo"])
        gem = th[th.index.get_level_values("modelo").str.match(gemelas)]
        g, modo_g = gem["rmse_f"].idxmin() if len(gem) else (None, None)
        ref = th["rmse_f"].get(("persistencia", "iterado"), np.nan)
        for modo, fila in th.loc[principal].iterrows():
            est, p = (diebold_mariano(ev["perdidas"][(principal, h, modo)],
                                      ev["perdidas"][(g, h, modo_g)], h, nucleo)
                      if g is not None else (np.nan, np.nan))
            filas.append({"h": h, "modo": modo, "rmse_f": fila["rmse_f"],
                          "rmse_f/persistencia": fila["rmse_f"] / ref, "mejor_gemela": g,
                          "rmse_f_gemela": gem["rmse_f"].min() if g is not None else np.nan,
                          "dm": est, "dm_p_valor": p, "picp": fila["picp"],
                          "mpiw": fila["mpiw"], "winkler": fila["winkler"]})
    return pd.DataFrame(filas)


def sin_atipicos(unidades, i_ini: int, dias, desfases=(1,)) -> np.ndarray:
    """Máscara de la prueba (filas i_ini..T-1), False en los `dias` y en los días d + k,
    k en `desfases`: los pronósticos cuyo estado de origen contiene un día atípico (a h y con
    rezago i, el origen de t incluye t - h - i + 1). Un día atípico del entrenamiento también
    saca de la prueba los días que parten de él."""
    d = pd.DatetimeIndex(pd.to_datetime(dias)).normalize()
    fuera = d.append([d + pd.Timedelta(days=int(k)) for k in desfases])
    return ~pd.DatetimeIndex(unidades)[i_ini:].normalize().isin(fuera)


def subconjunto(ev: dict, mascara, tau, nivel: float = 0.95, pesos_tau=None) -> dict:
    """La evaluación `ev` sólo en los días de la prueba con `mascara` True: recalcula la tabla
    y recorta pérdidas, pronósticos y observaciones (para `resumen_principal` y `pruebas_dm`).
    Sin ventanas móviles, porque los días que quedan no son contiguos. El nivel de las bandas
    debe ser el de `evaluar_modelos`; Diebold-Mariano sobre la serie recortada es aproximado."""
    dom = como_dominio(tau, pesos_tau)
    m = np.asarray(mascara, dtype=bool)
    if m.shape != (ev["obs"].shape[0],):
        raise ValueError("mascara debe tener un valor por día de la prueba.")
    obs, filas, pron = ev["obs"][m], [], {}
    for (nombre, h, modo, banda), (pred, li, ls) in ev["pronosticos"].items():
        pron[(nombre, h, modo, banda)] = (pred[m], li[m], ls[m])
        filas.append({"modelo": nombre, "h": h, "modo": modo, "banda": banda,
                      **evaluar(obs, pred[m], dom, li[m], ls[m], nivel)})
    return {"tabla": pd.DataFrame(filas), "ventanas": None,
            "perdidas": {k: L[m] for k, L in ev["perdidas"].items()},
            "pronosticos": pron, "obs": obs, "i_ini": ev["i_ini"], "mascara": m}


def ljung_box_residuos(E, tau, rezagos=(7, 14), pesos_tau=None) -> pd.DataFrame:
    """Ljung-Box sobre tres resúmenes de los residuos E (n, G): el nivel ∫e_t (dinámica
    lineal no capturada), la norma ||e_t|| y su cuadrado (heterocedasticidad)."""
    dom = como_dominio(tau, pesos_tau)
    E = np.asarray(E, dtype=float)
    norma2 = E**2 @ dom.w
    series = {"nivel": E @ dom.w, "norma": np.sqrt(norma2), "norma2": norma2}
    filas = []
    for nombre, x in series.items():
        for k in rezagos:
            Q, p = ljung_box(x, int(k))
            filas.append({"serie": nombre, "rezagos": int(k), "Q": Q, "p_valor": p})
    return pd.DataFrame(filas)
