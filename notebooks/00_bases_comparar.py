"""00_bases_comparar: las bases elegidas por el pipeline R (00_bases.R) contra el paquete Python.

Correr desde la raiz:  PYTHONUTF8=1 python notebooks/00_bases_comparar.py
Lee data/functional/ y reports/00_bases/errores_<serie>.csv; escribe en reports/00_bases/
comparacion_R_python.csv (una fila por configuracion elegida) y comparacion_errores_R_python.csv
(todas las filas de errores_<serie>.csv; diferencias relativas a la norma L2 media de las
curvas de la serie, o a max |x| en L-infinito, para que K = G, con error ~1e-12, no las infle).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model_times_series_fd.bases import (BaseBSpline, BaseFourier, BaseSplinet, BaseTramos,
                                         BaseWavelet)
from model_times_series_fd.bases.splinets.splinet import METODOS

RAIZ = Path(__file__).resolve().parents[1]
DIR_FUN = RAIZ / "data" / "functional"
DIR_REP = RAIZ / "reports" / "00_bases"
SERIES = ["btc", "beijing", "electricidad"]
FRAC_ENT = 0.8
UMBRAL_SOPORTE = 1e-10          # relativo a max |phi_j|
MASA_SOPORTE = 0.95             # soporte efectivo: puntos con el 95 % de la norma L2 de phi_j
TIPO_A_METODO = {v: k for k, v in METODOS.items()}
NIVEL_WAVELET = {24: 3, 288: 5}


def leer_curvas(serie):
    X = pd.read_csv(RAIZ / "data" / "processed" / f"curvas_{serie}.csv", index_col=0)
    i_ini = int(round(FRAC_ENT * len(X)))
    return X.to_numpy(float), i_ini


def construir(base, variante, K, tau, hiper=None):
    """Base Python equivalente a la del pipeline R."""
    G = tau.size
    if base == "splinet":
        tipo, resto = variante.split("_", 1)
        periodica = resto == "p"
        return BaseSplinet(tau, K=K, metodo=TIPO_A_METODO[tipo], periodica=periodica,
                           borde="cero" if resto == "np_cero" else "extendido")
    if base == "wavelet":
        nivel = hiper["niveles"] if hiper else NIVEL_WAVELET[G]
        return BaseWavelet(tau, variante, nivel, K=K)
    if base == "tramos":
        return BaseTramos(tau, G // K)
    if base == "bspline":
        return BaseBSpline(tau, K)
    if base == "fourier":
        return BaseFourier(tau, K)
    raise ValueError(base)


def errores(X, Xh, w):
    R = X - Xh
    A = np.abs(R)
    return np.sqrt(np.mean(R**2 @ w)), A.max(axis=1).mean(), A.max()


def localidad(Phi, w):
    """Fraccion del dominio (puntos de la grilla) del soporte de cada funcion: no nula y efectiva."""
    A = np.abs(Phi)
    no_nula = (A > UMBRAL_SOPORTE * A.max(axis=0)).mean(axis=0)
    e = np.sort(Phi**2 * w[:, None], axis=0)[::-1]
    acum = np.cumsum(e, axis=0) / e.sum(axis=0)
    efectiva = ((acum < MASA_SOPORTE).sum(axis=0) + 1) / Phi.shape[0]
    return no_nula, efectiva


def comparar_elegidos():
    filas = []
    for serie in SERIES:
        X, i_ini = leer_curvas(serie)
        G = X.shape[1]
        tau = np.arange(1, G + 1) / G
        for f in sorted(DIR_FUN.glob(f"meta_{serie}_*.json")):
            meta = json.loads(f.read_text(encoding="utf8"))
            base, variante, K = meta["base"], meta["variante"], meta["K"]
            suf = f"{serie}_{base}_{variante}"
            Phi_R = pd.read_csv(DIR_FUN / f"phi_{suf}.csv", index_col=0).to_numpy(float)
            C_R = pd.read_csv(DIR_FUN / f"coef_{suf}.csv", index_col=0).to_numpy(float)
            gram_R = pd.read_csv(DIR_FUN / f"gram_{suf}.csv", index_col=0).to_numpy(float)
            b = construir(base, variante, K, tau, meta["hiperparametros"])
            Phi = b.Phi
            gram = Phi.T @ (Phi * b.w[:, None])
            C = b.coeficientes(X)
            Xh = b.suavizar(X)
            e_ent = errores(X[:i_ini], Xh[:i_ini], b.w)
            e_pru = errores(X[i_ini:], Xh[i_ini:], b.w)
            no_nula, efectiva = localidad(Phi, b.w)
            err_R = meta["errores"]
            filas.append(dict(
                serie=serie, base=base, variante=variante, G=G, K=K,
                max_dif_phi=np.abs(Phi_R - Phi).max(),
                max_dif_coef=np.abs(C_R - C).max(),
                max_dif_coef_rel=np.abs(C_R - C).max() / np.abs(C_R).max(),
                max_dif_gram=np.abs(gram_R - gram).max(),
                l2_ent_R=err_R["l2_ent"], l2_ent_py=e_ent[0],
                dif_l2_ent=abs(err_R["l2_ent"] - e_ent[0]),
                l2_pru_R=err_R["l2_pru"], l2_pru_py=e_pru[0],
                dif_l2_pru=abs(err_R["l2_pru"] - e_pru[0]),
                dif_linf_max_pru=abs(err_R["linf_max_pru"] - e_pru[2]),
                desv_gram_identidad=np.abs(gram - np.eye(K)).max(),
                soporte_medio=no_nula.mean(), soporte_efectivo_medio=efectiva.mean(),
            ))
    return pd.DataFrame(filas)


def comparar_errores():
    filas = []
    for serie in SERIES:
        X, i_ini = leer_curvas(serie)
        G = X.shape[1]
        tau = np.arange(1, G + 1) / G
        tab = pd.read_csv(DIR_REP / f"errores_{serie}.csv")
        w = BaseTramos(tau, 1).w
        escala = np.sqrt(np.mean(X**2 @ w))          # norma L2 media de las curvas
        for r in tab.itertuples():
            b = construir(r.base, r.variante, r.K, tau)
            Xh = b.suavizar(X)
            e_ent = errores(X[:i_ini], Xh[:i_ini], b.w)
            e_pru = errores(X[i_ini:], Xh[i_ini:], b.w)
            g = b.gcv(X[:i_ini])
            filas.append(dict(
                serie=serie, base=r.base, variante=r.variante, K=r.K,
                l2_ent_R=r.l2_ent, l2_ent_py=e_ent[0], l2_pru_R=r.l2_pru, l2_pru_py=e_pru[0],
                dif_rel_l2_ent=abs(r.l2_ent - e_ent[0]) / escala,
                dif_rel_l2_pru=abs(r.l2_pru - e_pru[0]) / escala,
                dif_rel_linf_max_pru=abs(r.linf_max_pru - e_pru[2]) / np.abs(X).max(),
                gcv_py=g,
                dif_rel_gcv=0.0 if np.isinf(g) and np.isinf(r.gcv) else abs(r.gcv - g) / escala**2,
                elegido_R=r.elegido,
            ))
    tab = pd.DataFrame(filas)
    # K elegido en Python con la misma regla (GCV minimo).
    tab["elegido_py"] = False
    for _, g in tab.groupby(["serie", "base", "variante"]):
        tab.loc[g.gcv_py.idxmin(), "elegido_py"] = True
    return tab


if __name__ == "__main__":
    elegidos = comparar_elegidos()
    elegidos.to_csv(DIR_REP / "comparacion_R_python.csv", index=False)
    errores_tab = comparar_errores()
    errores_tab.to_csv(DIR_REP / "comparacion_errores_R_python.csv",
                                              index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 100)
    print(elegidos[["serie", "base", "variante", "K", "max_dif_phi", "max_dif_coef_rel",
                    "max_dif_gram", "dif_l2_ent", "dif_l2_pru",
                    "soporte_medio", "soporte_efectivo_medio"]].to_string(index=False))
    print(errores_tab.groupby(["base", "variante"])[
        ["dif_rel_l2_ent", "dif_rel_l2_pru", "dif_rel_linf_max_pru", "dif_rel_gcv"]].max()
        .to_string())
    print("K elegido distinto entre R y Python:",
          int((errores_tab.elegido_R != errores_tab.elegido_py).sum()))
