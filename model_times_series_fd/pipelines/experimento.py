"""Experimento rodante configurable: fechas, largo de entrenamiento, curva y metodo.

Protocolo (sin look-ahead):
1. Curvas de las unidades entre `inicio` y `fin` (el resto de la serie no se usa).
2. Primera ventana = las primeras `ventana` unidades. Con ella sola se eligen J (si se
   suaviza) y los hiperparametros del metodo; despues quedan fijos.
3. Para cada origen t >= ventana - 1: se ajusta el modelo con X[t-ventana+1..t] y se
   pronostican t+1..t+H; se avanza una unidad.
4. Se evalua contra la curva observada (la suavizada si hay base), junto a las
   referencias media de la ventana, curva cero y persistencia, en los mismos dias.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..bases.bsplines import BaseBSpline
from ..bases.fourier import BaseFourier
from ..bases.suavizado import elegir_K
from ..analisis import curvas_por_unidad
from ..models.far.far_bosq import FARBosq
from ..models.far.far_ko import FactoresPredictivos, seleccionar_factores
from .rodante import pronostico_rodante, tabla_rodante

__all__ = ["Configuracion", "preparar_curvas", "ejecutar", "resumen"]

_BASES = {"bspline": BaseBSpline, "fourier": BaseFourier}


@dataclass
class Configuracion:
    inicio: str                       # primera unidad del experimento (incluida)
    fin: str                          # ultima unidad (incluida)
    ventana: int                      # unidades de entrenamiento en cada ajuste
    metodo: str = "bosq"              # "bosq" (FPCA + Yule-Walker) o "ko" (factores predictivos)
    curva: str = "retorno"            # "retorno", "log_apertura" (CIDR) o "log_vol"
    unidad: str = "1D"
    frecuencia: str = "5min"
    base: str | None = None           # None (sin suavizar), "bspline" o "fourier"
    horizontes: tuple = (1, 2, 3)
    p_max: int = 10                   # bosq: maximo de componentes FPCA
    ks: tuple = (1, 2, 3)             # ko: rangos candidatos
    alphas: tuple = (1e-2, 1e-1, 1.0, 10.0)
    frac_val: float = 0.2             # validacion dentro de la primera ventana
    nivel: float = 0.95
    w: int = 30                       # ventana de metricas (en origenes)
    criterio: str = "prediccion"      # bosq: componentes por "prediccion" (RMSE_F) o "varianza"
    varianza: float = 0.95            # bosq con criterio "varianza": proporcion explicada

    def __post_init__(self):
        if self.metodo not in ("bosq", "ko"):
            raise ValueError("metodo debe ser 'bosq' o 'ko'.")
        if self.criterio not in ("prediccion", "varianza"):
            raise ValueError("criterio debe ser 'prediccion' o 'varianza'.")
        if not 0 < self.varianza <= 1:
            raise ValueError("varianza debe estar en (0, 1].")
        if self.base not in (None, "bspline", "fourier"):
            raise ValueError("base debe ser None, 'bspline' o 'fourier'.")
        self.horizontes = tuple(self.horizontes)


def preparar_curvas(velas, cfg: Configuracion):
    """(X, unidades, tau, J): curvas del tramo, suavizadas con J elegido en la primera ventana."""
    X, u, tau, _ = curvas_por_unidad(velas, cfg.unidad, cfg.frecuencia, cfg.curva)
    tz = u.tz
    sel = (u >= pd.Timestamp(cfg.inicio, tz=tz)) & (u <= pd.Timestamp(cfg.fin, tz=tz))
    X, u = X[sel], u[sel]
    if len(X) < cfg.ventana + max(cfg.horizontes) + 1:
        raise ValueError(f"El tramo tiene {len(X)} unidades; no alcanza para ventana={cfg.ventana} "
                         f"y horizontes={cfg.horizontes}.")
    J = None
    if cfg.base is not None:
        Base, G = _BASES[cfg.base], tau.size
        rango = range(4, G // 2 + 1) if cfg.base == "bspline" else range(3, G // 2 + 1, 2)
        J, _ = elegir_K(X[:cfg.ventana], lambda K: Base(tau, K), rango)
        X = Base(tau, J).suavizar(X)
    return X, u, tau, J


def _hiperparametros(primera, tau, cfg: Configuracion) -> dict:
    if cfg.metodo == "bosq":
        componentes = "prediccion" if cfg.criterio == "prediccion" else float(cfg.varianza)
        far = FARBosq(tau, 1, componentes, max_componentes=cfg.p_max,
                      frac_val=cfg.frac_val).ajustar(primera)
        acum = np.cumsum(far.autovalores_) / far.autovalores_.sum()
        tabla = (far.seleccion_.errores if cfg.criterio == "prediccion"
                 else {k + 1: float(v) for k, v in enumerate(acum[:50])})
        return {"p": far.d_, "tabla": tabla}
    el, tabla = seleccionar_factores(primera, tau, cfg.ks, cfg.alphas, frac_val=cfg.frac_val)
    return {"k": el["k"], "alpha": el["alpha"], "tabla": tabla}


def _fabrica(tau, cfg: Configuracion, hp: dict):
    if cfg.metodo == "bosq":
        return lambda: FARBosq(tau, 1, int(hp["p"]))
    return lambda: FactoresPredictivos(tau, hp["k"], hp["alpha"])


def ejecutar(velas, cfg: Configuracion) -> dict:
    X, u, tau, J = preparar_curvas(velas, cfg)
    hp = _hiperparametros(X[:cfg.ventana], tau, cfg)
    origenes = range(cfg.ventana - 1, len(X) - max(cfg.horizontes))
    por_h, diag = pronostico_rodante(X, tau, cfg.ventana, cfg.horizontes, origenes,
                                     nivel=cfg.nivel, fabrica=_fabrica(tau, cfg, hp))
    tab, ven = tabla_rodante(por_h, tau, nivel=cfg.nivel, w=min(cfg.w, len(origenes)))
    diag = diag.assign(fecha=u[diag.origen])
    return {"cfg": cfg, "X": X, "u": u, "tau": tau, "J": J, "hiper": hp,
            "por_h": por_h, "diag": diag, "tabla": tab, "ventanas": ven}


def resumen(res: dict) -> pd.DataFrame:
    """Por horizonte: error del FAR relativo a cada referencia, dias ganados y cobertura."""
    tab, filas = res["tabla"], []
    rm = tab.pivot(index="h", columns="modelo", values="rmse_f")
    far = tab[tab.modelo == "FAR"].set_index("h")
    for h, r in res["por_h"].items():
        e_far = ((r["obs"] - r["FAR"]) ** 2).mean(axis=1)
        filas.append({
            "h": h, "dias": len(r["obs"]), "rmse_FAR": rm.loc[h, "FAR"],
            "FAR/cero": rm.loc[h, "FAR"] / rm.loc[h, "cero"],
            "FAR/media": rm.loc[h, "FAR"] / rm.loc[h, "media"],
            "FAR/persistencia": rm.loc[h, "FAR"] / rm.loc[h, "persistencia"],
            "dias_gana_a_cero": float((e_far < (r["obs"] ** 2).mean(axis=1)).mean()),
            "picp": far.loc[h, "picp"], "picp_simultaneo": far.loc[h, "picp_simultaneo"],
            "mpiw": far.loc[h, "mpiw"]})
    return pd.DataFrame(filas).set_index("h")


def configuracion_como_tabla(res: dict) -> pd.Series:
    cfg = asdict(res["cfg"])
    cfg.update({k: v for k, v in res["hiper"].items() if k != "tabla"})
    cfg.update({"J": res["J"], "unidades_en_tramo": len(res["X"]), "G": res["tau"].size,
                "origenes": len(res["diag"]),
                "primer_pronostico": res["u"][res["por_h"][1]["objetivo"][0]].date(),
                "ultimo_pronostico": res["u"][res["por_h"][1]["objetivo"][-1]].date()})
    return pd.Series(cfg, dtype=object)
