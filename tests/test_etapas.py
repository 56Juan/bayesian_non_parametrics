import json

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.bases.fpca import BaseFPCA
from model_times_series_fd.fit.pruebas import diebold_mariano, ljung_box
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.gemelas import (Ingenuo, Media, T1Nivel, T2UltimoValor, T3PorPunto,
                                                  seleccionar_gemelas)
from model_times_series_fd.pipelines.etapas import (comparar_bases, estacionalidad_semanal,
                                                    evaluar_modelos, guardar_configuracion,
                                                    ljung_box_residuos, pruebas_dm, representar,
                                                    resumen_por_horizonte, resumen_principal,
                                                    sin_atipicos, subconjunto, unir_evaluaciones)
from model_times_series_fd.utils.quadrature import Dominio

G = 24
DOM = Dominio(np.arange(1, G + 1) / G)


def far1(T=400, phi=0.6, semilla=0):
    """Curvas FAR(1) suaves: X_{t+1} = phi X_t + ruido con forma."""
    rng = np.random.default_rng(semilla)
    t = DOM.tau
    forma = np.column_stack([np.ones(G), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    X = np.zeros((T, G))
    for i in range(1, T):
        X[i] = phi * X[i - 1] + forma @ (rng.normal(size=3) * [1, 0.5, 0.3]) + 0.05 * rng.normal(size=G)
    return X + 2.0


# ---------------------------------------------------------------- bases

def test_fpca_reconstruye_con_rango_completo_y_es_ortonormal():
    X = far1(60)
    b = BaseFPCA(DOM, G).ajustar(X)
    assert np.allclose(b.suavizar(X), X, atol=1e-8)
    V = b.V_
    assert np.allclose(V.T @ (V * DOM.w[:, None]), np.eye(G), atol=1e-8)
    assert np.all(np.diff(b.proporcion_varianza()) >= -1e-12)


def test_comparar_bases_error_baja_con_K_y_salta_invalidos():
    X = far1(80)
    t = comparar_bases(X[:60], DOM, [3, 4, 5, 6, 8, 12], X_eval=X[60:])
    assert set(t.base) == {"bspline", "fourier", "fpca"}
    assert set(t[t.base == "fourier"].K) == {3, 5}                 # Fourier sólo impar
    assert set(t[t.base == "bspline"].K) == {4, 5, 6, 8, 12}       # B-spline cúbico: K >= 4
    for _, s in t.groupby("base"):
        assert np.all(np.diff(s.error_l2.to_numpy()) <= 1e-12)


def test_representar_elige_K_solo_con_entrenamiento():
    X = far1(120)
    Xs, info = representar(X, DOM, 80, "bspline")
    Y = X.copy()
    Y[80:] += np.random.default_rng(1).normal(scale=3, size=Y[80:].shape)
    Ys, info2 = representar(Y, DOM, 80, "bspline")
    assert info["K"] == info2["K"]
    assert np.allclose(Xs[:80], Ys[:80])
    Xf, inf = representar(X, DOM, 80, "fpca", varianza=0.9)
    assert inf["criterio"][inf["K"]] >= 0.9 and (inf["K"] == 1 or inf["criterio"][inf["K"] - 1] < 0.9)
    assert representar(X, DOM, 80, None)[1]["K"] is None


# ---------------------------------------------------------------- gemelas

def test_ingenuo_y_media():
    X = far1(50)
    p = Ingenuo(DOM, 1).ajustar(X).predecir(X, 3)
    assert np.allclose(p, X)                                  # origen k -> X_k
    s = Ingenuo(DOM, 7).ajustar(X)
    assert np.allclose(s.predecir(X, 2), X[1:50 - 5])          # X_{o+2-7}: estado j = 5
    assert np.allclose(s.predecir(X, 9), X[1:50 - 5])          # k = 14, j = 5
    assert np.allclose(Media(DOM).ajustar(X).predecir(X[:5]), X.mean(axis=0))


def test_t3_recupera_ar_por_punto_y_t1_el_nivel():
    rng = np.random.default_rng(3)
    T = 3000
    phi = np.linspace(0.2, 0.8, G)
    X = np.zeros((T, G))
    for i in range(1, T):
        X[i] = 1.0 + phi * X[i - 1] + rng.normal(size=G)
    m = T3PorPunto(DOM, [1]).ajustar(X)
    assert np.allclose(m.phi_[0], phi, atol=0.06)
    p = m.predecir(X[-3:], 2)
    assert np.allclose(p, m.c_ + m.phi_[0] * (m.c_ + m.phi_[0] * X[-3:]))
    t1 = T1Nivel(DOM, [1, 2]).ajustar(X)
    y = X @ DOM.w
    yh = t1.c_ + t1.phi_ @ [y[-1], y[-2]]
    assert np.isclose(t1.predecir(X[-2:], 1)[0] @ DOM.w, yh)


def test_t2_directo_usa_el_ultimo_valor():
    X = far1(300)
    m = T2UltimoValor(DOM, [1, 7]).ajustar(X)
    p = m.predecir(X[-10:], 2)
    assert p.shape == (4, G)
    B = m._coef[2]
    assert np.allclose(p[-1], B[0] + B[1] * X[-1, -1] + B[2] * X[-7, -1])


def test_seleccionar_gemelas_ajusta_todas():
    modelos, tabla = seleccionar_gemelas(far1(300), DOM, pliegues=2)
    assert set(modelos) == {"media", "persistencia", "semanal", "T1", "T2", "T3"}
    assert tabla.groupby("gemela").elegido.sum().eq(1).all()


# ---------------------------------------------------------------- evaluación

def test_evaluar_modelos_alinea_y_suma_la_estacionalidad():
    X = far1(260)
    i_ini = 200
    gem, _ = seleccionar_gemelas(X[:i_ini], DOM)
    ko = FactoresPredictivos(DOM, 2, 1e-2).ajustar(X[:i_ini])
    ev = evaluar_modelos({"KO": ko, **gem}, X, i_ini, DOM, horizontes=(1, 3), w=20)
    p, li, ls = ev["pronosticos"][("persistencia", 3, "iterado", "puntual")]
    assert np.allclose(p, X[i_ini - 3:-3]) and np.all(li <= p) and np.all(p <= ls)
    assert ("KO", 3, "directo") in ev["perdidas"] and ("T1", 3, "directo") not in ev["perdidas"]
    assert ("KO", 1, "directo") not in ev["perdidas"]     # a h = 1 directo = iterado
    n_filas = (1 + 2) * 2 + 6 * 2 * 2                     # KO: modos de h=1 y h=3, x banda; gemelas
    assert len(ev["tabla"]) == n_filas
    assert np.allclose(ev["perdidas"][("media", 1, "iterado")],
                       (X[i_ini:] - X[:i_ini].mean(0)) ** 2 @ DOM.w)
    u = pd.date_range("2020-01-01", periods=len(X), freq="D")
    S = estacionalidad_semanal(X, u, i_ini)
    ev2 = evaluar_modelos({"media_dsem": Media(DOM).ajustar((X - S)[:i_ini])}, X, i_ini, DOM,
                          w=None, estacional=S)
    esperado = S[i_ini:] + (X - S)[:i_ini].mean(0)
    assert np.allclose(ev2["pronosticos"][("media_dsem", 1, "iterado", "puntual")][0], esperado)
    juntas = unir_evaluaciones(ev, ev2)
    assert len(juntas["tabla"]) == n_filas + 2
    r = resumen_por_horizonte(juntas)
    assert np.allclose(r.loc[(1, "persistencia", "iterado"), "rmse_f/persistencia"], 1.0)
    dm = pruebas_dm(juntas, "KO")
    assert set(dm.rival) == {"media", "persistencia", "semanal", "T1", "T2", "T3", "media_dsem"}
    assert len(dm) == 7 + 6 * 2                           # h = 1: 7 rivales; h = 3: 6 rivales x 2 modos


def test_resumen_principal_y_sensibilidad_sin_atipicos():
    X = far1(260)
    i_ini = 200
    gem, _ = seleccionar_gemelas(X[:i_ini], DOM)
    ko = FactoresPredictivos(DOM, 2, 1e-2).ajustar(X[:i_ini])
    ev = evaluar_modelos({"KO": ko, **gem}, X, i_ini, DOM, horizontes=(1, 3), w=None)
    r = resumen_principal(ev, "KO")
    assert set(zip(r.h, r.modo)) == {(1, "iterado"), (3, "iterado"), (3, "directo")}
    t = ev["tabla"][(ev["tabla"].banda == "puntual") & ev["tabla"].modelo.str.match(r"^T\d")]
    for h, g in r.groupby("h").mejor_gemela.first().items():
        assert g == t[t.h == h].set_index("modelo").rmse_f.idxmin()     # la mejor en la prueba
    f = r[r.h == 1].iloc[0]
    est, _ = diebold_mariano(ev["perdidas"][("KO", 1, "iterado")],
                             ev["perdidas"][(f.mejor_gemela, 1, "iterado")], 1)
    assert np.isclose(f.dm, est)

    u = pd.date_range("2020-01-01", periods=len(X), freq="D")
    masc = sin_atipicos(u, i_ini, [u[i_ini - 1], u[i_ini + 10]], desfases=(1, 3))
    assert list(np.flatnonzero(~masc)) == [0, 2, 10, 11, 13]         # el del entrenamiento saca 0 y 2
    sub = subconjunto(ev, masc, DOM)
    assert sub["obs"].shape[0] == masc.sum() and sub["ventanas"] is None
    assert np.array_equal(sub["perdidas"][("KO", 3, "directo")],
                          ev["perdidas"][("KO", 3, "directo")][masc])
    pd.testing.assert_frame_equal(subconjunto(ev, np.ones(60, bool), DOM)["tabla"], ev["tabla"])
    assert len(resumen_principal(sub, "KO")) == len(r)
    with pytest.raises(ValueError):
        subconjunto(ev, masc[:-1], DOM)


def test_estacionalidad_semanal_solo_usa_entrenamiento():
    X = far1(100)
    u = pd.date_range("2021-03-01", periods=100, freq="D")
    Y = X.copy()
    Y[70:] += 5
    assert np.allclose(estacionalidad_semanal(X, u, 70), estacionalidad_semanal(Y, u, 70))


# ---------------------------------------------------------------- pruebas

def test_diebold_mariano():
    rng = np.random.default_rng(0)
    a, b = rng.chisquare(1, 500), rng.chisquare(1, 500)
    est, p = diebold_mariano(a, b, 1)
    d = a - b
    hln = d.mean() / np.sqrt(d.var() / d.size) * np.sqrt((d.size - 1) / d.size)
    assert np.isclose(est, hln) and p > 0.01
    est, p = diebold_mariano(0.5 * a, b, 3)
    assert est < 0 and p < 1e-6
    assert np.isnan(diebold_mariano(a, a, 1)[0])


def test_ljung_box_distingue_ruido_de_ar():
    rng = np.random.default_rng(1)
    e = rng.normal(size=600)
    x = np.zeros(600)
    for i in range(1, 600):
        x[i] = 0.5 * x[i - 1] + e[i]
    assert ljung_box(e, 10)[1] > 0.01 and ljung_box(x, 10)[1] < 1e-6
    t = ljung_box_residuos(np.outer(x, np.ones(G)), DOM, rezagos=(5,))
    assert t.set_index("serie").loc["nivel", "p_valor"] < 1e-6


def test_guardar_configuracion(tmp_path):
    cfg = {"HORIZONTES": (1, 7), "CORTE": pd.Timestamp("2014-01-01"), "K": np.int64(5),
           "KS": range(1, 4), "anidado": {"a": (1, 2)}}
    r = guardar_configuracion(cfg, tmp_path / "x" / "config.json")
    leido = json.loads(r.read_text(encoding="utf-8"))
    assert leido["HORIZONTES"] == [1, 7] and leido["K"] == 5 and leido["anidado"]["a"] == [1, 2]
    assert leido["CORTE"].startswith("2014-01-01")


@pytest.mark.parametrize("Clase", [T1Nivel, T2UltimoValor, T3PorPunto])
def test_gemelas_sin_nucleo(Clase):
    m = Clase(DOM, [1]).ajustar(far1(50))
    assert np.isnan(m.radio_espectral()) and np.isnan(m.proporcion_explicada())
    with pytest.raises(NotImplementedError):
        m.nucleo()
