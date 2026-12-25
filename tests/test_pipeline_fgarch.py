import warnings

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.models.garch_funcional import FGARCH11, VarianzaConstante, qlike_f
from model_times_series_fd.pipelines.fgarch import (
    candidatos_fgarch, construir_fgarch, evaluar_varianza, finalistas, guardar_pronosticos_varianza,
    innovaciones_media, ljung_box_estandarizados, perdida_qlike, pruebas_dm_qlike, transformar,
    validar_varianza)
from model_times_series_fd.utils.quadrature import Dominio

G = 24
DOM = Dominio(np.arange(1, G + 1) / G)


def garch_simulado(T=500, seed=0):
    """Innovaciones con volatilidad persistente común, perfil en τ y shocks correlacionados en τ."""
    rng = np.random.default_rng(seed)
    perfil = 1 + 0.5 * np.sin(2 * np.pi * DOM.tau)
    s2, Y = 1.0, np.empty((T, G))
    for t in range(T):
        eps = 0.9 * rng.standard_normal() + np.sqrt(0.19) * rng.standard_normal(G)
        Y[t] = np.sqrt(s2 * perfil) * eps
        s2 = 0.1 + 0.15 * np.mean(Y[t] ** 2 / perfil) + 0.75 * s2
    return Y


@pytest.fixture(scope="module")
def serie():
    rng = np.random.default_rng(1)
    T = 400
    unidades = pd.date_range("2020-01-01", periods=T, freq="D")
    semanal = np.sin(2 * np.pi * unidades.dayofweek.to_numpy() / 7)[:, None] * np.cos(np.pi * DOM.tau)
    X = np.empty((T, G))
    X[0] = 0
    E = garch_simulado(T, 2)
    for t in range(1, T):
        X[t] = 0.5 * X[t - 1] + E[t]
    return X + 3 * semanal + 10, unidades


def test_transformar():
    X = np.array([[1.0, np.e]])
    assert np.allclose(transformar(X, "log"), [[0, 1]])
    assert np.array_equal(transformar(X, None), X)
    with pytest.raises(ValueError):
        transformar(-X, "log")
    with pytest.raises(ValueError):
        transformar(X, "raiz")


def test_innovaciones_sin_look_ahead(serie):
    X, u = serie
    i = 300
    a = innovaciones_media(X, u, i, DOM, (1, 7), True, componentes=3)
    X2 = X.copy()
    X2[i + 5:] += 50.0                                   # cambiar el futuro no toca lo anterior
    b = innovaciones_media(X2, u, i, DOM, (1, 7), True, componentes=3)
    assert a["k0"] == i - 7 and a["Y"].shape == (X.shape[0] - 7, G)
    assert np.array_equal(a["filas"], np.arange(7, X.shape[0]))
    assert np.allclose(a["Y"][: a["k0"] + 5], b["Y"][: b["k0"] + 5])
    assert np.allclose(a["obs"] - a["pred"], a["Y"][a["k0"]:])
    c = innovaciones_media(X, u, i, DOM, None, False)
    assert c["k0"] == i and np.allclose(c["Y"][:i].mean(axis=0), 0)


def test_construir_fgarch():
    Y = garch_simulado(200)
    assert construir_fgarch(DOM, "bspline", 3).M == 3
    assert construir_fgarch(DOM, "tramos", 4).positividad
    assert not construir_fgarch(DOM, "fourier", 3).positividad
    assert construir_fgarch(DOM, "fpca", 2, Y_ent=Y).M == 2
    with pytest.raises(ValueError):
        construir_fgarch(DOM, "fourier", 3, "qml")       # QML exige base no negativa
    with pytest.raises(ValueError):
        construir_fgarch(DOM, "tramos", 5)               # 5 no divide a 24
    with pytest.raises(ValueError):
        construir_fgarch(DOM, "fpca", 2)
    c = candidatos_fgarch({"bspline": [2, 3], "fourier": [3]})
    assert {(x["base"], x["estimador"]) for x in c} == {("bspline", "mco"), ("bspline", "qml"),
                                                        ("fourier", "mco")}


def test_perdida_qlike_coincide_con_qlike_f():
    Y = garch_simulado(50)
    S2 = np.full_like(Y, 1.3)
    assert np.isclose(perdida_qlike(Y, S2, DOM).mean(), qlike_f(Y, S2, DOM.tau))


def test_validacion_y_finalistas():
    Y = garch_simulado(500)
    cand = candidatos_fgarch({"tramos": [1, 2], "fourier": [1, 4]}, ("mco",))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tab = validar_varianza(Y, DOM, cand, 0.2, 2)
        modelos, res, principal = finalistas(tab, Y, DOM)
    assert list(tab["base"][:2]) == ["constante", "ewma"]
    assert np.isinf(tab.loc[(tab.base == "fourier") & (tab.M == 4), "qlike_val"]).all()  # Fourier par
    assert principal.startswith("FGARCH_") and res["principal"].sum() == 1
    assert {"constante", "ewma", principal} <= set(modelos)
    # la volatilidad es persistente: el FGARCH gana a la constante en validación
    q_cte = tab.loc[tab.base == "constante", "qlike_val"].iloc[0]
    assert tab.loc[tab.base == "tramos", "qlike_val"].min() < q_cte
    assert np.isfinite(res.loc[res.principal, "lyapunov_producto"]).all()


def test_evaluar_varianza_alineacion(tmp_path):
    Y = garch_simulado(300)
    k0 = 200
    mod = construir_fgarch(DOM, "tramos", 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod.ajustar(Y[:k0])
    ref = VarianzaConstante(DOM).ajustar(Y[:k0])
    pred = np.zeros((100, G))
    ev = evaluar_varianza({"fg": mod, "cte": ref}, Y, k0, pred, Y[k0:], DOM, w=20)
    # σ² del día k0 + j usa y hasta k0 + j - 1: coincide con filtrar sólo esa historia
    j = 37
    assert np.allclose(ev["varianzas"]["fg"][j], mod.pronostico_varianza(Y[:k0 + j])[-1])
    _, li, ls = ev["pronosticos"][("fg", 1, "puntual")]
    assert np.all(li < ls) and li.shape == (100, G)
    t = ev["tabla"].set_index(["modelo", "banda"])
    assert {"qlike", "picp", "mpiw", "winkler"} <= set(t.columns)
    assert np.isclose(t.loc[("cte", "puntual"), "qlike"], qlike_f(Y[k0:], ev["varianzas"]["cte"], DOM.tau))
    dm = pruebas_dm_qlike(ev, "fg")
    assert list(dm["rival"]) == ["cte"]
    lb = ljung_box_estandarizados(ev, DOM)
    assert set(lb["modelo"]) == {"fg", "cte"} and set(lb["serie"]) == {"nivel", "norma", "norma2"}
    ruta = guardar_pronosticos_varianza(ev, pd.date_range("2021-01-01", periods=100), range(G),
                                        tmp_path / "p.csv.gz", con_bandas=["fg"])
    df = pd.read_csv(ruta)
    assert set(df["valor"]) == {"sigma2", "pred", "li", "ls"}
    assert len(df) == 100 * (2 + 1 + 4)
    assert isinstance(mod, FGARCH11)
