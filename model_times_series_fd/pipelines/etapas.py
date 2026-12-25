"""Etapas comunes de los notebooks por metodología FAR.

Cada notebook: 1 parámetros (`guardar_configuracion`), 2 datos y partición
(`analisis.conjuntos`), 3 base y representación (`comparar_bases`, `representar`),
4 entrenamiento (en el notebook, con su método; aquí `estacionalidad_semanal`) y
5 evaluación (`evaluar_modelos`, `resumen_por_horizonte`, `pruebas_dm`,
`resumen_principal`, `ljung_box_residuos`). Todo lo que se estima usa sólo las filas < i_ini.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..bases.bsplines import BaseBSpline
from ..bases.fourier import BaseFourier
from ..bases.splinets import BaseSplinet
from ..bases.tramos import BaseTramos
from ..bases.wavelets import BaseWavelet
from ..bases.suavizado import elegir_K
from ..fit.metricas import evaluar, evaluar_ventanas
from ..fit.pruebas import diebold_mariano, ljung_box
from ..utils.quadrature import como_dominio
from .pronostico import pronostico_modelo

__all__ = ["CorreccionSemanal", "guardar_configuracion", "guardar_modelos", "guardar_pronosticos", "nivel_wavelet", "construir_base", "comparar_bases",
           "representar", "estacionalidad_semanal", "evaluar_modelos", "evaluar_pronosticos", "unir_evaluaciones",
           "resumen_por_horizonte", "pruebas_dm", "resumen_principal", "elegir_principales",
           "filtrar_dias", "ljung_box_residuos"]

BASES = ("bspline", "fourier", "splinet", "wavelet", "tramos")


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


def guardar_modelos(modelos: dict, ruta) -> Path:
    """Empaqueta los modelos ajustados ({etiqueta: modelo}) con pickle."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("wb") as f:
        pickle.dump(modelos, f)
    return ruta


def guardar_pronosticos(ev: dict, unidades, columnas, ruta, con_bandas=()) -> Path:
    """Pronósticos de la prueba en CSV largo: fecha (día pronosticado), modelo, h, banda,
    valor ("pred", "li" o "ls") y una columna por τ, con 6 cifras significativas (comprimido si
    `ruta` termina en .gz). El puntual va de todos los modelos; las bandas, sólo de los de
    `con_bandas`."""
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:]
    partes = []
    for (modelo, h, banda), (pred, li, ls) in ev["pronosticos"].items():
        valores = [("pred", pred)] if banda == "puntual" else []
        if modelo in con_bandas:
            valores += [("li", li), ("ls", ls)]
        for valor, M in valores:
            df = pd.DataFrame(M, columns=list(columnas))
            df.insert(0, "valor", valor)
            df.insert(0, "banda", banda if valor != "pred" else "")
            df.insert(0, "h", h)
            df.insert(0, "modelo", modelo)
            df.insert(0, "fecha", fechas)
            partes.append(df)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(partes, ignore_index=True).to_csv(ruta, index=False, float_format="%.6g")
    return ruta


# ---------------------------------------------------------------- 3. base

def nivel_wavelet(G: int) -> int:
    """Mayor J <= 5 con G divisible por 2^J (la transformada periódica es ortogonal)."""
    J = 0
    while J < 5 and G % 2 ** (J + 1) == 0:
        J += 1
    return J


def construir_base(base: str, tau, K: int, pesos_tau=None, **opciones):
    """Suavizador de `base` con K funciones; K inválido para la base da ValueError.

    Opciones: splinet `metodo` ("splinet", "gram_schmidt", "bilateral"), `periodica`, `borde`
    ("extendido", "cero"); wavelet `familia` ("la8", "d4", "haar", "c6", ...), `nivel`
    (por defecto `nivel_wavelet(G)`); tramos: K debe dividir a G.
    """
    dom = como_dominio(tau, pesos_tau)
    G = dom.tau.size
    if base == "bspline":
        return BaseBSpline(dom, K, **opciones)
    if base == "fourier":
        return BaseFourier(dom, K)
    if base == "splinet":
        return BaseSplinet(dom, K=K, **opciones)
    if base == "wavelet":
        familia = opciones.get("familia", "la8")
        return BaseWavelet(dom, familia, opciones.get("nivel", nivel_wavelet(G)), K=K)
    if base == "tramos":
        if K < 1 or G % K:
            raise ValueError(f"K = {K} debe dividir a G = {G}.")
        return BaseTramos(dom, G // K)
    raise ValueError(f"base debe ser una de {BASES}; recibido {base!r}.")


def comparar_bases(X_ent, tau, Ks, bases=BASES, X_eval=None, pesos_tau=None,
                   opciones: dict | None = None) -> pd.DataFrame:
    """Error de reconstrucción según K: L2 (raíz del promedio de ||x - x̂||²), L∞ medio y
    máximo, más el GCV.

    El GCV sale de `X_ent`; el error se mide en `X_eval` (por defecto X_ent).
    Los K inválidos para una base (Fourier par, B-spline con K < 4, wavelet fuera de los
    cortes de nivel, tramos que no dividen a G) se saltan. `opciones`: {base: opciones de
    `construir_base`}.
    """
    opciones = opciones or {}
    dom = como_dominio(tau, pesos_tau)
    X_ent = np.asarray(X_ent, dtype=float)
    X_eval = X_ent if X_eval is None else np.asarray(X_eval, dtype=float)
    filas = []
    for base in bases:
        for K in Ks:
            try:
                b = construir_base(base, dom, int(K), **opciones.get(base, {}))
            except ValueError:
                continue
            R = np.abs(X_eval - b.suavizar(X_eval))
            fila = {"base": base, "K": int(K),
                    "error_l2": float(np.sqrt(np.mean(R**2 @ dom.w))),
                    "error_linf_medio": float(R.max(axis=1).mean()),
                    "error_linf_max": float(R.max()), "gcv": b.gcv(X_ent)}
            filas.append(fila)
    return pd.DataFrame(filas)


def representar(X, tau, i_ini: int, base: str | None = "bspline", K: int | None = None,
                candidatos=None, pesos_tau=None, opciones: dict | None = None):
    """(X representada, info). K fijo, o el de menor GCV con las filas < i_ini entre
    `candidatos` (por defecto 1..G // 2; los inválidos para la base se saltan). `opciones` va a
    `construir_base`. Cada curva se proyecta con sus propios puntos; base=None deja X como está."""
    X = np.asarray(X, dtype=float)
    if base is None:
        return X.copy(), {"base": None, "K": None}
    dom = como_dominio(tau, pesos_tau)
    X_ent, G = X[:i_ini], X.shape[1]
    tabla = None
    opciones = opciones or {}
    if K is None:
        candidatos = range(1, G // 2 + 1) if candidatos is None else candidatos
        K, tabla = elegir_K(X_ent, lambda k: construir_base(base, dom, k, **opciones), candidatos)
    b = construir_base(base, dom, int(K), **opciones)
    return b.suavizar(X), {"base": base, "opciones": opciones, "K": int(K), "criterio": tabla,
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


class CorreccionSemanal:
    """`pliegue` de la validación para modelos ajustados sobre Z = X - S, con S la media
    semanal de las filas < i_ini: `self(a)` = S - S_a, así Z + self(a) = X - S_a, la media
    semanal estimada sólo con las filas < a del bloque que empieza en a.

    Se pasa como `pliegue=` a `FARBosq`, `seleccionar_factores`, `seleccionar_canonico` y
    `seleccionar_gemelas`; es una clase (no una función local) para que el modelo se guarde con
    pickle.
    """

    def __init__(self, X, unidades, i_ini: int):
        self.X = np.asarray(X, dtype=float)
        self.unidades = pd.DatetimeIndex(unidades)
        self.S = estacionalidad_semanal(self.X, self.unidades, i_ini)

    def __call__(self, a: int) -> np.ndarray:
        return self.S - estacionalidad_semanal(self.X, self.unidades, int(a))


# ---------------------------------------------------------------- 5. evaluación

def evaluar_modelos(modelos: dict, X, i_ini: int, tau, horizontes=(1,),
                    nivel: float = 0.95, w: int | None = 30,
                    estacional=None, bandas=("puntual", "simultaneo"), pesos_tau=None,
                    observado=None) -> dict:
    """Pronóstico de la prueba (filas i_ini..T-1) con cada modelo ya ajustado y sus métricas.

    `modelos`: {nombre: modelo con el contrato ModeloFAR, ajustado con las filas < i_ini}.
    Con `estacional` (T, G) los modelos se ajustaron sobre X - estacional: se pronostica
    esa serie y se le suma `estacional` antes de evaluar contra X. El pronóstico a h pasos es
    iterado. Las bandas son cuantiles de los residuos de entrenamiento a cada h
    (`ModeloFAR.intervalos`).

    Devuelve {"tabla": métricas globales por (modelo, h, banda), "ventanas": métricas
    en ventanas móviles de w días (None si w es None), "perdidas": {(modelo, h):
    ||e_t||² por día}, "pronosticos": {(modelo, h, banda): (pred, li, ls)},
    "obs": X[i_ini:], "i_ini": i_ini}.

    X es la curva representada: sirve para comparar modelos de una misma base. `observado`
    (T, G), la serie observada sin representar (c.X), agrega "tabla_observado" y
    "perdidas_observado" con los mismos pronósticos medidos contra ella: el objetivo común para
    comparar entre bases.
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    S = np.zeros_like(X) if estacional is None else np.asarray(estacional, dtype=float)
    if S.shape != X.shape:
        raise ValueError("estacional debe tener la forma de X.")
    Z, s_p = X - S, S[i_ini:]
    pron = {}
    for nombre, mod in modelos.items():
        for h in horizontes:
            for banda in bandas:
                pred, li, ls = pronostico_modelo(mod, Z, i_ini, h, nivel, banda)
                pron[(nombre, h, banda)] = (pred + s_p, li + s_p, ls + s_p)
    return evaluar_pronosticos(pron, X, i_ini, dom, nivel, w, observado=observado)


def evaluar_pronosticos(pronosticos: dict, X, i_ini: int, tau, nivel: float = 0.95,
                        w: int | None = 30, pesos_tau=None, observado=None) -> dict:
    """Métricas de pronósticos ya hechos {(modelo, h, banda): (pred, li, ls)} de los días
    i_ini..T-1 contra X[i_ini:] (y contra `observado`, si se da). Mismo dict que
    `evaluar_modelos`; lo usan el corte fijo y la evaluación rodante."""
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    obs = X[i_ini:]
    obs_o = None
    if observado is not None:
        obs_o = np.asarray(observado, dtype=float)
        if obs_o.shape != X.shape:
            raise ValueError("observado debe tener la forma de X.")
        obs_o = obs_o[i_ini:]
    filas, vent, perdidas, filas_o, perdidas_o = [], [], {}, [], {}
    for (nombre, h, banda), (pred, li, ls) in pronosticos.items():
        if pred.shape != obs.shape:
            raise ValueError(f"Pronóstico de {nombre}, h={h}: forma {pred.shape}, se esperaba {obs.shape}.")
        clave = {"modelo": nombre, "h": h, "banda": banda}
        filas.append({**clave, **evaluar(obs, pred, dom, li, ls, nivel)})
        if obs_o is not None:
            filas_o.append({**clave, **evaluar(obs_o, pred, dom, li, ls, nivel)})
        if w:
            vent.append(evaluar_ventanas(obs, pred, dom, w, li, ls, nivel=nivel).assign(**clave))
        perdidas[(nombre, h)] = (obs - pred) ** 2 @ dom.w
        if obs_o is not None:
            perdidas_o[(nombre, h)] = (obs_o - pred) ** 2 @ dom.w
    ev = {"tabla": pd.DataFrame(filas),
          "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
          "perdidas": perdidas, "pronosticos": dict(pronosticos), "obs": obs, "i_ini": i_ini}
    if obs_o is not None:
        ev.update(tabla_observado=pd.DataFrame(filas_o), perdidas_observado=perdidas_o,
                  obs_observado=obs_o)
    return ev


def unir_evaluaciones(*evs) -> dict:
    """Junta evaluaciones de la misma prueba (p. ej. con y sin `estacional`)."""
    if any(not np.array_equal(e["obs"], evs[0]["obs"]) for e in evs):
        raise ValueError("Las evaluaciones no comparten la prueba.")
    vent = [e["ventanas"] for e in evs if e["ventanas"] is not None]
    ev = {"tabla": pd.concat([e["tabla"] for e in evs], ignore_index=True),
          "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
          "perdidas": {k: v for e in evs for k, v in e["perdidas"].items()},
          "pronosticos": {k: v for e in evs for k, v in e["pronosticos"].items()},
          "obs": evs[0]["obs"], "i_ini": evs[0]["i_ini"]}
    con_obs = ["tabla_observado" in e for e in evs]
    if any(con_obs):
        if not all(con_obs):
            raise ValueError("Todas las evaluaciones deben traer `observado`, o ninguna.")
        ev.update(tabla_observado=pd.concat([e["tabla_observado"] for e in evs], ignore_index=True),
                  perdidas_observado={k: v for e in evs for k, v in e["perdidas_observado"].items()},
                  obs_observado=evs[0]["obs_observado"])
    return ev


def resumen_por_horizonte(ev: dict, metricas=("rmse_f", "mae_f", "winkler", "picp", "mpiw"),
                          banda: str = "puntual", relativo_a: str | None = "persistencia",
                          relativas=("rmse_f", "winkler"), tabla: str = "tabla") -> pd.DataFrame:
    """Métricas por (h, modelo) en una banda, con `relativas` divididas por las de
    `relativo_a` en el mismo h (< 1: mejor que esa referencia), el mismo denominador para todos
    los modelos (con y sin _dsem). `tabla`: "tabla" (contra la curva representada) o
    "tabla_observado" (contra la serie observada)."""
    t = ev[tabla][ev[tabla]["banda"] == banda]
    r = t.set_index(["h", "modelo"])[list(metricas)].sort_index()
    if relativo_a is not None:
        ref = t.set_index(["modelo", "h"])[list(relativas)]
        claves = [(relativo_a, h) for h, _ in r.index]
        for m in relativas:
            r[f"{m}/{relativo_a}"] = r[m].to_numpy() / ref[m].reindex(claves).to_numpy()
    return r


def pruebas_dm(ev: dict, modelo: str, rivales=None, nucleo: str = "uniforme") -> pd.DataFrame:
    """Diebold-Mariano (HLN) de `modelo` contra cada rival, por h, sobre ||e_t||².

    dm < 0: `modelo` tiene menor pérdida; perdida_rel = media(modelo) / media(rival) - 1.
    """
    P = ev["perdidas"]
    filas = []
    for (nom, h), L in P.items():
        if nom != modelo:
            continue
        for (riv, h2), L2 in P.items():
            if riv == modelo or h2 != h or (rivales is not None and riv not in rivales):
                continue
            est, p = diebold_mariano(L, L2, h, nucleo)
            filas.append({"modelo": modelo, "h": h, "rival": riv, "n": L.size, "dm": est,
                          "p_valor": p, "perdida_rel": float(L.mean() / L2.mean() - 1)})
    return pd.DataFrame(filas)


def resumen_principal(ev: dict, principal: str, gemelas: str = r"^T\d", banda: str = "puntual",
                      nucleo: str = "uniforme") -> pd.DataFrame:
    """Una fila por h del `principal`: RMSE_F y RMSE_F / persistencia (la cruda, el mismo
    denominador que `resumen_por_horizonte`), la mejor gemela (modelos cuyo nombre calza con
    `gemelas`) elegida en la prueba, por lo que es un rival conservador, Diebold-Mariano contra
    ella y PICP, MPIW y Winkler de la `banda`."""
    t = ev["tabla"][ev["tabla"]["banda"] == banda]
    filas = []
    for h, th in t.groupby("h"):
        th = th.set_index("modelo")
        gem = th[th.index.str.match(gemelas)]
        g = gem["rmse_f"].idxmin() if len(gem) else None
        ref = th["rmse_f"].get("persistencia", np.nan)
        fila = th.loc[principal]
        est, p = (diebold_mariano(ev["perdidas"][(principal, h)], ev["perdidas"][(g, h)], h, nucleo)
                  if g is not None else (np.nan, np.nan))
        filas.append({"h": h, "rmse_f": fila["rmse_f"],
                      "rmse_f/persistencia": fila["rmse_f"] / ref,
                      "mejor_gemela": g,
                      "rmse_f_gemela": gem["rmse_f"].min() if g is not None else np.nan,
                      "dm": est, "dm_p_valor": p, "picp": fila["picp"],
                      "mpiw": fila["mpiw"], "winkler": fila["winkler"]})
    return pd.DataFrame(filas)


def elegir_principales(seleccion: pd.DataFrame, margen: float = 0.0) -> tuple[dict, str]:
    """({familia: modelo}, modelo global) por rmse_val de validación, con desempate por
    parsimonia: entre los candidatos con rmse_val <= mínimo * (1 + `margen`) gana el de menos
    rezagos y, a igual número, el de menor d. `seleccion`: columnas modelo, familia, rezagos
    (lista o su texto), d y rmse_val."""
    t = seleccion.copy()
    t["_n_rez"] = [len(r) if isinstance(r, (list, tuple)) else len(str(r).strip("[]").split(","))
                   for r in t["rezagos"]]

    def mejor(g):
        g = g[g["rmse_val"] <= g["rmse_val"].min() * (1 + margen)]
        return g.sort_values(["_n_rez", "d", "rmse_val"], kind="stable")["modelo"].iloc[0]

    return {f: mejor(g) for f, g in t.groupby("familia")}, mejor(t)


def filtrar_dias(ev: dict, conservar, tau, nivel: float = 0.95, pesos_tau=None) -> dict:
    """`ev` con sólo los días evaluados donde `conservar` (bool, un valor por fila de
    `ev["obs"]`) es verdadero: tablas, pérdidas y pronósticos recortados (sin ventanas). Para
    la sensibilidad sin días atípicos (p. ej. feriados); las pruebas sobre días no consecutivos
    son aproximadas."""
    dom = como_dominio(tau, pesos_tau)
    c = np.asarray(conservar, dtype=bool)
    if c.shape != (ev["obs"].shape[0],):
        raise ValueError("conservar debe tener un valor por día evaluado.")
    corte = lambda a: None if a is None else a[c]
    pron = {k: tuple(corte(a) for a in v) for k, v in ev["pronosticos"].items()}
    obs = ev["obs"][c]
    out = {"tabla": pd.DataFrame([{"modelo": n, "h": h, "banda": b,
                                    **evaluar(obs, p, dom, li, ls, nivel)}
                                   for (n, h, b), (p, li, ls) in pron.items()]),
           "ventanas": None, "perdidas": {k: v[c] for k, v in ev["perdidas"].items()},
           "pronosticos": pron, "obs": obs, "i_ini": ev["i_ini"], "conservar": c}
    if "obs_observado" in ev:
        oo = ev["obs_observado"][c]
        out.update(obs_observado=oo,
                   perdidas_observado={k: v[c] for k, v in ev["perdidas_observado"].items()},
                   tabla_observado=pd.DataFrame([{"modelo": n, "h": h, "banda": b,
                                                  **evaluar(oo, p, dom, li, ls, nivel)}
                                                 for (n, h, b), (p, li, ls) in pron.items()]))
    return out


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
