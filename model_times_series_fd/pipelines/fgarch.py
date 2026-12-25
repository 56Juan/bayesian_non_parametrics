"""Etapas del notebook del FGARCH funcional (`04_FGARCH`).

1 transformación de la serie (`transformar`); 2 modelo de media y curvas de innovación
(`innovaciones_media`); 3 base y orden del FGARCH por QLIKE en validación hacia adelante
(`construir_fgarch`, `validar_varianza`, `finalistas`); 4 evaluación de la varianza y de las
bandas media + σ·cuantil en la prueba (`evaluar_varianza`, `pruebas_dm_qlike`,
`ljung_box_estandarizados`, `guardar_pronosticos_varianza`).

Convención: X (T, G) son las curvas; la prueba son las filas i_ini..T-1. Las innovaciones Y
(N, G) son los residuos del modelo de media: en entrenamiento, en muestra (filas `filas` de X,
desde el rezago máximo); en la prueba, el error de pronóstico a un paso. Y[k0:] son los días de
prueba. Todo lo que se estima (media, FAR, base, parámetros, cuantiles) usa sólo filas < i_ini.

Funciones
---------
- `transformar(X, ...)`: aplica la transformación de la serie (ninguna o log), punto a punto.
- `innovaciones_media(X, unidades, i_ini, tau, ...)`: ajusta el modelo de media y devuelve sus
  curvas de innovación.
- `construir_fgarch(tau, base, M, ...)`: construye un FGARCH(1,1) sin ajustar sobre una base de M
  funciones.
- `candidatos_fgarch(Ms, ...)`: arma la lista de candidatos (base, M, estimador) para
  `validar_varianza`.
- `perdida_qlike(Y, S2, tau, ...)`: calcula la QLIKE funcional de cada día.
- `validar_varianza(Y_ent, tau, candidatos, ...)`: calcula la QLIKE de validación hacia adelante de
  cada candidato y de las referencias.
- `finalistas(tabla, Y_ent, tau, ...)`: reajusta con todo el entrenamiento el mejor M de cada
  (base, estimador).
- `evaluar_varianza(modelos, Y, k0, pred, obs, tau, ...)`: calcula en la prueba la varianza a un
  paso y las bandas pred + σ·cuantil, con sus métricas.
- `pruebas_dm_qlike(ev, modelo, ...)`: aplica Diebold-Mariano a la QLIKE diaria de un modelo contra
  cada rival.
- `ljung_box_estandarizados(ev, tau, ...)`: aplica Ljung-Box a las innovaciones de prueba
  estandarizadas, e = y / σ.
- `guardar_pronosticos_varianza(ev, fechas, columnas, ruta, ...)`: guarda varianzas, media y bandas
  de la prueba en un CSV largo.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..fit.metricas import evaluar, evaluar_ventanas
from ..fit.pruebas import diebold_mariano
from ..models.far.comun import bloques_de_validacion
from ..models.far.far_bosq import FARBosq
from ..models.garch_funcional import EWMAFuncional, FGARCH11, VarianzaConstante
from ..utils.quadrature import como_dominio
from .etapas import construir_base, estacionalidad_semanal, ljung_box_residuos
from .pronostico import pronostico_modelo

__all__ = ["TRANSFORMACIONES", "BASES_FGARCH", "transformar", "innovaciones_media",
           "construir_fgarch", "candidatos_fgarch", "validar_varianza", "finalistas",
           "perdida_qlike", "evaluar_varianza", "pruebas_dm_qlike", "ljung_box_estandarizados",
           "guardar_pronosticos_varianza"]

TRANSFORMACIONES = (None, "log")
BASES_FGARCH = ("bspline", "tramos", "fourier", "splinet", "wavelet", "fpca")
_NO_NEGATIVAS = ("bspline", "tramos")


# ---------------------------------------------------------------- 1. transformación

def transformar(X, transformacion: str | None = None) -> np.ndarray:
    """Transformación punto a punto de las curvas; no hay look-ahead.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en la escala original.
    transformacion : {None, "log"}, por defecto None
        None deja X sin cambios; "log" es el logaritmo natural.

    Devuelve
    --------
    np.ndarray (T, G)
        Curvas transformadas, siempre una copia.

    Restricciones
    -------------
    - "log" exige X > 0 (ValueError); otra transformación da ValueError.
    - Los NaN se conservan.
    """
    X = np.asarray(X, dtype=float)
    if transformacion is None:
        return X.copy()
    if transformacion == "log":
        if np.any(X <= 0):
            raise ValueError("Hay valores <= 0: el logaritmo no está definido.")
        return np.log(X)
    raise ValueError(f"transformacion debe ser una de {TRANSFORMACIONES}; recibido {transformacion!r}.")


# ---------------------------------------------------------------- 2. modelo de media

def innovaciones_media(X, unidades, i_ini: int, tau, rezagos=(1, 7), desestacionalizar: bool = True,
                       componentes="prediccion", pesos_tau=None, **validacion) -> dict:
    """Modelo de media ajustado con las filas < i_ini y sus curvas de innovación.

    Media: (opcional) la curva media de entrenamiento del día de la semana, S, más un FAR de Bosq
    sobre X - S. Las innovaciones son la entrada del FGARCH.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : iterable de int o None, por defecto (1, 7)
        Rezagos del FAR; None no usa FAR: la media es S o, sin desestacionalizar, la curva media de
        entrenamiento.
    desestacionalizar : bool, por defecto True
        True resta la media semanal de entrenamiento.
    componentes : int, float o "prediccion", por defecto 'prediccion'
        Truncamiento del FAR (ver `FARBosq`).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    **validacion : dict
        max_componentes, frac_val, pliegues y h_val de `FARBosq`.

    Devuelve
    --------
    dict
        "modelo", "S", "Y" (N, G), "filas" (fila de X de cada innovación), "k0" (primera innovación
        de prueba), "pred" (pronóstico de X[i_ini:] a un paso), "obs" (X[i_ini:]) e "i_ini".

    Restricciones
    -------------
    - `rezagos` debe ser una lista o tupla, no un entero.
    - En entrenamiento son residuos en muestra; en la prueba, errores de pronóstico a un paso.
    - Sólo usa las filas < i_ini para estimar; el resto únicamente se transforma.
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    T = X.shape[0]
    S = estacionalidad_semanal(X, unidades, i_ini) if desestacionalizar else np.zeros_like(X)
    Z = X - S
    if rezagos is None:
        modelo = None
        mu = np.zeros(X.shape[1]) if desestacionalizar else Z[:i_ini].mean(axis=0)
        m = 0
        Y_ent = Z[:i_ini] - mu
        pred_z = np.broadcast_to(mu, (T - i_ini, X.shape[1]))
    else:
        modelo = FARBosq(dom, list(rezagos), componentes, **validacion).ajustar(Z[:i_ini])
        m = modelo.m
        Y_ent = modelo.residuos(Z[:i_ini])
        pred_z = pronostico_modelo(modelo, Z, i_ini, 1)[0]
    Y_pru = Z[i_ini:] - pred_z
    return {"modelo": modelo, "S": S, "Y": np.vstack([Y_ent, Y_pru]),
            "filas": np.arange(m, T), "k0": Y_ent.shape[0], "pred": pred_z + S[i_ini:],
            "obs": X[i_ini:], "i_ini": i_ini}


# ---------------------------------------------------------------- 3. FGARCH

def construir_fgarch(tau, base: str, M: int, estimador: str = "mco", Y_ent=None, pesos_tau=None,
                     opciones: dict | None = None, **kw) -> FGARCH11:
    """FGARCH(1,1) sin ajustar sobre una base de M funciones.

    "bspline" (`FGARCH11.con_bsplines`, grado min(3, M - 1)) y "tramos" son no negativas: MCO con
    cotas o QML. "fourier", "splinet" y "wavelet" (vía `construir_base`) tienen signos: sólo MCO,
    sin cotas. "fpca": autofunciones de la covarianza de y² de `Y_ent` (`FGARCH11.con_fpca`,
    intercepto δ̃).

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    base : str
        Una de `BASES_FGARCH`.
    M : int
        Número de funciones.
    estimador : {"mco", "qml"}, por defecto 'mco'
        Criterio de estimación.
    Y_ent : array-like (T, G) o None, por defecto None
        Innovaciones de entrenamiento; obligatorias con "fpca".
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    opciones : dict o None, por defecto None
        Opciones de `construir_base`; no se usan en "bspline" ni "fpca".
    **kw : dict
        Otras opciones de `FGARCH11`.

    Devuelve
    --------
    FGARCH11
        Modelo sin ajustar.

    Restricciones
    -------------
    - ValueError ante una combinación inválida de base, M y estimador, o si falta `Y_ent` con
      "fpca".
    """
    dom = como_dominio(tau, pesos_tau)
    if base == "bspline":
        return FGARCH11.con_bsplines(dom, int(M), estimador=estimador, **kw)
    if base == "fpca":
        if Y_ent is None:
            raise ValueError("La base 'fpca' sale de las innovaciones de entrenamiento: falta Y_ent.")
        return FGARCH11.con_fpca(dom, Y_ent, int(M), estimador=estimador, **kw)
    if base not in BASES_FGARCH:
        raise ValueError(f"base debe ser una de {BASES_FGARCH}; recibido {base!r}.")
    Phi = construir_base(base, dom, int(M), **(opciones or {})).Phi
    return FGARCH11(dom, Phi, estimador=estimador, **kw)


def candidatos_fgarch(Ms: dict, estimadores=("mco", "qml")) -> list[dict]:
    """Lista de candidatos (base, M, estimador) para `validar_varianza`.

    Parámetros
    ----------
    Ms : dict[str, iterable de int]
        {base: valores de M}.
    estimadores : iterable de str, por defecto ('mco', 'qml')
        "mco" y/o "qml".

    Devuelve
    --------
    list[dict]
        Un dict por candidato, con base, M y estimador.

    Restricciones
    -------------
    - QML sólo se genera en bases no negativas ("bspline" y "tramos").
    - No valida los nombres de las bases ni los M: lo hace `construir_fgarch`.
    """
    out = []
    for base, lista in Ms.items():
        for est in estimadores:
            if est == "qml" and base not in _NO_NEGATIVAS:
                continue
            out += [{"base": base, "M": int(M), "estimador": est} for M in lista]
    return out


def perdida_qlike(Y, S2, tau, pesos_tau=None) -> np.ndarray:
    """QLIKE funcional por día: ∫ (y² / σ² + log σ²) dτ.

    Parámetros
    ----------
    Y : array-like (n, G)
        Curvas de innovación.
    S2 : array-like (n, G)
        Varianza condicional, alineada con Y.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    np.ndarray (n,)
        Pérdida de cada día; menor es mejor.

    Restricciones
    -------------
    - S2 estrictamente positiva; no se valida (da infinito o NaN).
    """
    w = como_dominio(tau, pesos_tau).w
    Y, S2 = np.atleast_2d(Y), np.atleast_2d(S2)
    return (Y**2 / S2 + np.log(S2)) @ w


def _ajustar(c: dict, dom, Y, opciones):
    """Ajusta un candidato capturando avisos y errores de estimación.

    Parámetros
    ----------
    c : dict
        Candidato: base, M y estimador; "lam" si es EWMA y, opcional, "kw" para `FGARCH11`.
    dom : Dominio
        Grilla y pesos de cuadratura.
    Y : np.ndarray (n, G)
        Innovaciones con que se ajusta.
    opciones : dict
        {base: opciones de `construir_base`}.

    Devuelve
    --------
    tuple[ModeloVarianza o None, int, str]
        (modelo ajustado o None, número de avisos, mensaje de error).

    Restricciones
    -------------
    - Sólo captura ValueError y LinAlgError; otros errores se propagan.
    """
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        try:
            if c["base"] == "constante":
                mod = VarianzaConstante(dom).ajustar(Y)
            elif c["base"] == "ewma":
                mod = EWMAFuncional(dom, c["lam"]).ajustar(Y)
            else:
                mod = construir_fgarch(dom, c["base"], c["M"], c["estimador"], Y_ent=Y,
                                       opciones=opciones.get(c["base"]), **c.get("kw", {})).ajustar(Y)
        except (ValueError, np.linalg.LinAlgError) as e:
            return None, len(avisos), str(e)
    return mod, len(avisos), ""


def _referencias(lam: float) -> list[dict]:
    """Candidatos de referencia: varianza constante y EWMA.

    Parámetros
    ----------
    lam : float
        Factor de decaimiento de la referencia EWMA.

    Devuelve
    --------
    list[dict]
        Dos candidatos en el formato de `_ajustar`, con M NaN.

    Restricciones
    -------------
    - `lam` en [0, 1]; no se valida.
    """
    return [{"base": "constante", "M": np.nan, "estimador": ""},
            {"base": "ewma", "M": np.nan, "estimador": "", "lam": lam}]


def validar_varianza(Y_ent, tau, candidatos: list[dict], frac_val: float = 0.2, pliegues: int = 3,
                     lam: float = 0.94, opciones: dict | None = None, pesos_tau=None) -> pd.DataFrame:
    """QLIKE de validación hacia adelante de cada candidato y de las referencias.

    En cada bloque (a, b) el modelo se ajusta con Y_ent[:a] (la base FPCA también) y se filtra con
    parámetros fijos sobre Y_ent[:b]: σ²_{t|t-1} usa sólo y hasta t - 1. qlike_val es el promedio
    de los bloques.

    Parámetros
    ----------
    Y_ent : array-like (T, G)
        Innovaciones de entrenamiento, en orden temporal.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    candidatos : list[dict]
        Los de `candidatos_fgarch`.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 3
        Bloques consecutivos de la validación, con ventana expansiva.
    lam : float, por defecto 0.94
        Factor de decaimiento de la referencia EWMA.
    opciones : dict o None, por defecto None
        {base: opciones de `construir_base`}.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Una fila por candidato: base, M, estimador, qlike_val, qlike_bloques, frac_piso (fracción
        de σ² en el piso, la señal de σ² ≈ 0 en algún τ), avisos (de convergencia o
        estacionariedad), error y segundos.

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - Un candidato que no se puede ajustar o da σ² no finita queda con qlike_val infinito.
    - Ajusta cada candidato una vez por bloque: puede ser lento.
    """
    dom = como_dominio(tau, pesos_tau)
    Y_ent = np.asarray(Y_ent, dtype=float)
    opciones = opciones or {}
    bloques = bloques_de_validacion(Y_ent.shape[0], frac_val, pliegues)
    filas = []
    for c in [*_referencias(lam), *candidatos]:
        t0, q, piso, avisos, error = time.perf_counter(), [], [], 0, ""
        for a, b in bloques:
            mod, n_av, error = _ajustar(c, dom, Y_ent[:a], opciones)
            avisos += n_av
            if mod is None:
                q = [np.inf]
                break
            S2 = mod.varianza_en_muestra(Y_ent[:b])[a:b]
            q.append(float(perdida_qlike(Y_ent[a:b], S2, dom).mean()) if np.all(np.isfinite(S2))
                     else np.inf)
            piso.append(float(getattr(mod, "frac_piso_", 0.0) or 0.0))
        filas.append({"base": c["base"], "M": c["M"], "estimador": c["estimador"],
                      "qlike_val": float(np.mean(q)), "qlike_bloques": q,
                      "frac_piso": float(np.mean(piso)) if piso else np.nan, "avisos": avisos,
                      "error": error, "segundos": time.perf_counter() - t0})
    t = pd.DataFrame(filas)
    t["qlike_val"] = t["qlike_val"].where(np.isfinite(t["qlike_val"]), np.inf)
    return t


def finalistas(tabla: pd.DataFrame, Y_ent, tau, lam: float = 0.94, opciones: dict | None = None,
               pesos_tau=None) -> tuple[dict, pd.DataFrame, str]:
    """El mejor M de cada (base, estimador), reajustado con todo el entrenamiento.

    Agrega las referencias. El principal es el FGARCH de menor qlike_val. El resumen trae
    persistencia, los exponentes de Lyapunov ("hs", la condición suficiente del paper, y
    "producto", el que decide la estacionariedad), frac_piso y número de parámetros.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La que devuelve `validar_varianza`.
    Y_ent : array-like (T, G)
        Innovaciones de entrenamiento, en orden temporal.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    lam : float, por defecto 0.94
        Factor de decaimiento de la referencia EWMA.
    opciones : dict o None, por defecto None
        {base: opciones de `construir_base`}.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    tuple[dict, pd.DataFrame, str]
        ({etiqueta: modelo}, resumen por finalista, etiqueta del principal).

    Restricciones
    -------------
    - RuntimeError si ningún FGARCH tiene QLIKE de validación finito.
    - Un finalista que falla al reajustarse se omite con un aviso; debe quedar al menos un FGARCH.
    - `lam` y `opciones` deben ser los mismos de la validación.
    """
    dom = como_dominio(tau, pesos_tau)
    opciones = opciones or {}
    fg = tabla[~tabla["base"].isin(["constante", "ewma"]) & np.isfinite(tabla["qlike_val"])]
    if fg.empty:
        raise RuntimeError("Ningún candidato FGARCH tiene QLIKE de validación finito.")
    mejores = fg.loc[fg.groupby(["base", "estimador"])["qlike_val"].idxmin()]
    mejores = mejores.sort_values("qlike_val")
    q_ref = tabla.set_index("base")["qlike_val"]
    refs = [{**c, "qlike_val": float(q_ref.get(c["base"], np.nan))} for c in _referencias(lam)]
    modelos, filas = {}, []
    for c in [*refs, *mejores[["base", "M", "estimador", "qlike_val"]].to_dict("records")]:
        if c["base"] in ("constante", "ewma"):
            et = c["base"]
        else:
            et = f"FGARCH_{c['base']}_{int(c['M'])}_{c['estimador']}"
        mod, avisos, error = _ajustar(c, dom, Y_ent, opciones)
        if mod is None:
            warnings.warn(f"{et} no se pudo ajustar con todo el entrenamiento: {error}")
            continue
        modelos[et] = mod
        fila = {"modelo": et, "base": c["base"], "M": c["M"], "estimador": c["estimador"],
                "qlike_val": c["qlike_val"], "avisos": avisos}
        if isinstance(mod, FGARCH11):
            fila.update({"n_parametros": mod.n_parametros(), "persistencia": mod.persistencia(),
                         "lyapunov_hs": mod.exponente_lyapunov("hs"),
                         "lyapunov_producto": mod.exponente_lyapunov("producto"),
                         "frac_piso": mod.frac_piso_, "objetivo": mod.objetivo_})
        filas.append(fila)
    resumen = pd.DataFrame(filas)
    principal = resumen[~resumen["base"].isin(["constante", "ewma"])].iloc[0]["modelo"]
    resumen["principal"] = resumen["modelo"] == principal
    return modelos, resumen, principal


# ---------------------------------------------------------------- 4. evaluación

def evaluar_varianza(modelos: dict, Y, k0: int, pred, obs, tau, nivel: float = 0.95,
                     bandas=("puntual", "simultaneo"), w: int | None = 30, pesos_tau=None) -> dict:
    """Varianza a un paso y bandas pred + σ·cuantil en la prueba.

    Cada modelo de varianza filtra toda la secuencia Y con sus parámetros de entrenamiento:
    σ²_{t|t-1} usa y hasta t - 1. Las bandas son las de `ModeloVarianza.intervalos` (cuantiles de
    los ε de entrenamiento) sumadas al pronóstico de media; las de "constante" coinciden con las
    bandas propias del FAR (cuantiles de sus residuos por τ).

    Parámetros
    ----------
    modelos : dict[str, ModeloVarianza]
        {nombre: modelo ajustado con Y[:k0]}.
    Y : array-like (N, G)
        Innovaciones de entrenamiento y prueba, en orden temporal.
    k0 : int
        Primera innovación de prueba.
    pred : array-like (N - k0, G)
        Pronóstico de la media en la prueba.
    obs : array-like (N - k0, G)
        Curvas observadas en la prueba.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    bandas : iterable de str, por defecto ('puntual', 'simultaneo')
        Tipos de banda: "puntual" y/o "simultaneo".
    w : int o None, por defecto 30
        Largo de las ventanas móviles, en días; None no las calcula.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict
        Con la forma del de `pipelines.etapas.evaluar_modelos` (h = 1), para reusar sus gráficos:
        "tabla" (métricas más qlike), "ventanas", "perdidas" ({(modelo, 1): QLIKE por día}),
        "pronosticos" y "obs"; más "varianzas" ({modelo: σ² de prueba}) e "Y" (innovaciones de
        prueba).

    Restricciones
    -------------
    - Y[k0:], `pred` y `obs` deben tener la misma forma (ValueError); k0 >= 1.
    - Sólo a un paso y sin exógena.
    - "perdidas" es la QLIKE, no ||e_t||².
    """
    dom = como_dominio(tau, pesos_tau)
    Y = np.asarray(Y, dtype=float)
    pred, obs = np.asarray(pred, dtype=float), np.asarray(obs, dtype=float)
    Yp = Y[k0:]
    if Yp.shape != obs.shape or pred.shape != obs.shape:
        raise ValueError("Y[k0:], pred y obs deben tener la misma forma.")
    filas, vent, perdidas, pron, var = [], [], {}, {}, {}
    for nombre, mod in modelos.items():
        S2 = np.asarray(mod.varianza_en_muestra(Y))[k0:]
        var[nombre] = S2
        L = perdida_qlike(Yp, S2, dom)
        perdidas[(nombre, 1)] = L
        for banda in bandas:
            _, lo, hi = mod.intervalos(Y[:-1], 1, nivel, banda)
            li, ls = pred + lo[k0 - 1:], pred + hi[k0 - 1:]
            clave = {"modelo": nombre, "h": 1, "banda": banda}
            met = evaluar(obs, pred, dom, li, ls, nivel)
            filas.append({**clave, "qlike": float(L.mean()), **met})
            if w:
                vent.append(evaluar_ventanas(obs, pred, dom, w, li, ls, nivel=nivel).assign(**clave))
            pron[(nombre, 1, banda)] = (pred, li, ls)
    return {"tabla": pd.DataFrame(filas),
            "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
            "perdidas": perdidas, "pronosticos": pron, "obs": obs, "varianzas": var, "Y": Yp}


def pruebas_dm_qlike(ev: dict, modelo: str, rivales=None) -> pd.DataFrame:
    """Diebold-Mariano (HLN, h = 1) sobre la QLIKE diaria de un modelo contra cada rival.

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_varianza`.
    modelo : str
        Modelo de interés.
    rivales : iterable de str o None, por defecto None
        Rivales; None usa todos los demás.

    Devuelve
    --------
    pd.DataFrame
        Una fila por rival: n, qlike, qlike_rival, dif_qlike = media(modelo) - media(rival), dm y
        p_valor. dm < 0: `modelo` tiene menor QLIKE.

    Restricciones
    -------------
    - KeyError si `modelo` no está en `ev`.
    - No corrige los p-valores por comparaciones múltiples.
    """
    P = ev["perdidas"]
    L = P[(modelo, 1)]
    filas = []
    for (riv, _), L2 in P.items():
        if riv == modelo or (rivales is not None and riv not in rivales):
            continue
        est, p = diebold_mariano(L, L2, 1)
        filas.append({"modelo": modelo, "rival": riv, "n": L.size, "qlike": float(L.mean()),
                      "qlike_rival": float(L2.mean()), "dif_qlike": float(L.mean() - L2.mean()),
                      "dm": est, "p_valor": p})
    return pd.DataFrame(filas)


def ljung_box_estandarizados(ev: dict, tau, rezagos=(7, 14), pesos_tau=None) -> pd.DataFrame:
    """Ljung-Box de las innovaciones de prueba estandarizadas, e = y / σ, por modelo.

    "norma2" (∫e²) es la prueba sobre los cuadrados (heterocedasticidad que queda); "nivel" y
    "norma", como en `ljung_box_residuos`.

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_varianza`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : iterable de int, por defecto (7, 14)
        Números de autocorrelaciones a probar.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Una fila por (modelo, serie, rezagos): Q y p_valor.

    Restricciones
    -------------
    - 1 <= rezagos < días de prueba (ValueError) y varianzas positivas.
    """
    partes = [ljung_box_residuos(ev["Y"] / np.sqrt(S2), tau, rezagos, pesos_tau).assign(modelo=nom)
              for nom, S2 in ev["varianzas"].items()]
    return pd.concat(partes, ignore_index=True)


def guardar_pronosticos_varianza(ev: dict, fechas, columnas, ruta, con_bandas=None) -> Path:
    """Guarda varianzas, media y bandas de la prueba en un CSV largo.

    Columnas: fecha, modelo, banda, valor ("sigma2", "pred", "li", "ls") y una por τ, con 6 cifras
    significativas. σ² va de todos los modelos; pred, una vez (modelo "media").

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_varianza`.
    fechas : array-like de fechas
        Un día por fila de la prueba.
    columnas : iterable de str (G,)
        Nombre de cada punto de la grilla.
    ruta : str o Path
        Archivo de salida; se comprime si termina en .gz.
    con_bandas : iterable de str o None, por defecto None
        Modelos cuyas bandas se guardan; None, todos.

    Devuelve
    --------
    Path
        La ruta escrita.

    Restricciones
    -------------
    - `fechas` debe tener el largo de la prueba y `columnas`, G nombres.
    - Crea la carpeta y sobrescribe el archivo.
    """
    fechas = pd.DatetimeIndex(fechas)
    partes = []

    def agregar(M, modelo, banda, valor):
        """Agrega a `partes` una matriz en formato largo.

        Parámetros
        ----------
        M : np.ndarray (n, G)
            Valores, un día por fila.
        modelo : str
            Nombre del modelo.
        banda : str
            Tipo de banda; vacío si no aplica.
        valor : str
            "sigma2", "pred", "li" o "ls".

        Devuelve
        --------
        None
            Modifica la lista `partes` de la función que la contiene.

        Restricciones
        -------------
        - M debe tener una fila por fecha y una columna por punto.
        """
        df = pd.DataFrame(M, columns=list(columnas))
        df.insert(0, "valor", valor)
        df.insert(0, "banda", banda)
        df.insert(0, "modelo", modelo)
        df.insert(0, "fecha", fechas)
        partes.append(df)

    for nombre, S2 in ev["varianzas"].items():
        agregar(S2, nombre, "", "sigma2")
    pred_hecho = False
    for (nombre, _, banda), (pred, li, ls) in ev["pronosticos"].items():
        if not pred_hecho:
            agregar(pred, "media", "", "pred")
            pred_hecho = True
        if con_bandas is None or nombre in con_bandas:
            agregar(li, nombre, banda, "li")
            agregar(ls, nombre, banda, "ls")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(partes, ignore_index=True).to_csv(ruta, index=False, float_format="%.6g")
    return ruta
