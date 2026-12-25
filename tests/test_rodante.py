import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.gemelas import seleccionar_gemelas
from model_times_series_fd.pipelines.etapas import evaluar_modelos, evaluar_pronosticos
from model_times_series_fd.pipelines.rodante import (constructores_gemelas, inicio_rodante,
                                                     pronostico_rodante)
from model_times_series_fd.utils.quadrature import Dominio

G = 12
DOM = Dominio(np.arange(1, G + 1) / G)
U = pd.date_range("2021-01-04", periods=120, freq="D")


def serie(T=120, semilla=0):
    rng = np.random.default_rng(semilla)
    t = DOM.tau
    forma = np.column_stack([np.ones(G), np.sin(2 * np.pi * t)])
    X = np.zeros((T, G))
    for i in range(1, T):
        X[i] = 0.6 * X[i - 1] + forma @ rng.normal(size=2) + 0.05 * rng.normal(size=G)
    return X + 2 * np.sin(2 * np.pi * U.dayofweek.to_numpy()[:T] / 7)[:, None]


CONS = {"bosq": lambda: FARBosq(DOM, [1, 7], 2),
        "ko": lambda: FactoresPredictivos(DOM, 2, 1e-2, [1])}


def test_inicio_y_ventana_a_mano():
    X, V, H = serie(), 40, (1, 3)
    r = pronostico_rodante(CONS, X, U, V, H)
    ini = r["i_ini"]
    assert ini == inicio_rodante(V, H) == V + 2
    for h in H:
        for j in (ini, ini + 17, len(X) - 1):
            o = j - h
            m = CONS["bosq"]().ajustar(X[o - V + 1:o + 1])
            esperado = m.predecir(X[o - m.m + 1:o + 1], h)[0]
            assert np.allclose(r["pronosticos"][("bosq", h, "puntual")][0][j - ini], esperado)
    for clave, (p, li, ls) in r["pronosticos"].items():
        assert np.isfinite(p).all() and np.all(li <= p) and np.all(p <= ls)


@pytest.mark.parametrize("dsem", [False, True])
def test_sin_fuga_hacia_adelante(dsem):
    X, V, H = serie(), 40, (1, 2)
    r = pronostico_rodante(CONS, X, U, V, H, desestacionalizar=dsem)
    j0 = 80                                               # perturbar los días >= j0
    Xp = X.copy()
    Xp[j0:] += 50.0
    rp = pronostico_rodante(CONS, Xp, U, V, H, desestacionalizar=dsem)
    k = j0 - r["i_ini"]                                   # objetivos < j0: origenes < j0
    for clave in r["pronosticos"]:
        for A, B in zip(r["pronosticos"][clave], rp["pronosticos"][clave]):
            assert np.allclose(A[:k], B[:k])
            assert not np.allclose(A[k + 2:], B[k + 2:])


def test_media_semanal_de_la_ventana():
    X, V = serie(), 42
    r = pronostico_rodante({"bosq": CONS["bosq"]}, X, U, V, (1,), desestacionalizar=True)
    j = r["i_ini"] + 5
    o, dias = j - 1, U.dayofweek.to_numpy()
    W, d = X[o - V + 1:o + 1], dias[o - V + 1:o + 1]
    mu = np.stack([W[d == k].mean(0) for k in range(7)])
    m = CONS["bosq"]().ajustar(W - mu[d])
    esperado = m.predecir((W - mu[d])[-m.m:], 1)[0] + mu[dias[j]]
    assert np.allclose(r["pronosticos"][("bosq", 1, "puntual")][0][j - r["i_ini"]], esperado)


def test_gemelas_y_metricas_como_el_corte_fijo():
    X, V = serie(), 40
    gem, _ = seleccionar_gemelas(X[:V], DOM)
    cons = constructores_gemelas(gem, DOM)
    assert set(cons) == set(gem)
    r = pronostico_rodante(cons, X, U, V, (1,))
    ev = evaluar_pronosticos(r["pronosticos"], X, r["i_ini"], DOM, w=10, observado=X + 0.1)
    p = ev["pronosticos"][("persistencia", 1, "puntual")][0]
    assert np.allclose(p, X[r["i_ini"] - 1:-1])
    assert len(ev["tabla"]) == len(gem) * 2 and len(ev["tabla_observado"]) == len(gem) * 2
    i = 60                                                 # mismo cálculo que evaluar_modelos
    m = FARBosq(DOM, 1, 2).ajustar(X[:i])
    a = evaluar_modelos({"b": m}, X, i, DOM, w=None)
    from model_times_series_fd.pipelines.pronostico import pronostico_modelo
    pr = {("b", 1, b): pronostico_modelo(m, X, i, 1, 0.95, b) for b in ("puntual", "simultaneo")}
    e = evaluar_pronosticos(pr, X, i, DOM, w=None)
    pd.testing.assert_frame_equal(a["tabla"], e["tabla"])


def test_validaciones():
    with pytest.raises(ValueError):
        pronostico_rodante(CONS, serie(), U, 119, (3,))
    with pytest.raises(ValueError):
        pronostico_rodante(CONS, serie(), U, 5, (1,), desestacionalizar=True)
