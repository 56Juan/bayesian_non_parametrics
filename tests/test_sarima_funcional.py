"""SARIMA funcional: casos particulares conocidos, recuperación, gradiente y contrato."""

import pickle

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import exogenas_calendario
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.models.sarima_funcional import SARIMAFuncional, seleccionar_sarima
from model_times_series_fd.models.sarima_funcional.estimacion import (_GRANDE, _minimizar,
                                                                      _Problema, estimar,
                                                                      innovaciones)
from model_times_series_fd.models.sarima_funcional.polinomios import (coef_diferencia, diferenciar,
                                                                      expandir, radio)
from model_times_series_fd.pipelines.etapas import evaluar_modelos
from model_times_series_fd.utils.quadrature import Dominio

G = 24
DOM = Dominio(np.arange(1, G + 1) / G)
FORMA = np.stack([np.ones(G), np.sqrt(2) * np.sin(2 * np.pi * DOM.tau)])
PHI, PHIS = np.array([[0.6, 0.2], [-0.1, 0.4]]), np.array([[0.3, 0.0], [0.1, 0.2]])
THE, THES = np.array([[0.4, 0.1], [0.0, -0.3]]), np.array([[0.6, 0.0], [0.1, 0.5]])


def sarma(n, Phi=(), Phis=(), The=(), Thes=(), s=7, semilla=0, sd=(1.0, 0.5)):
    """Scores (n, 2) simulados con la ecuación del modelo."""
    A, M = expandir(Phi, Phis, s), expandir(The, Thes, s)
    e = np.random.default_rng(semilla).normal(size=(n + 200, 2)) * sd
    w = np.zeros_like(e)
    for t in range(20, len(e)):
        w[t] = (sum((A[l] @ w[t - l] for l in A), np.zeros(2)) + e[t]
                - sum((M[l] @ e[t - l] for l in M), np.zeros(2)))
    return w[200:]


@pytest.fixture(scope="module")
def estacional():
    """Serie (0, 1, 1)(0, 1, 1)_7: nivel y patrón semanal que cambian."""
    X = sarma(700, The=[np.diag([0.5, 0.3])], Thes=[np.diag([0.6, 0.6])]) @ FORMA
    delta = coef_diferencia(1, 1, 7)
    U = np.zeros((X.shape[0] + 8, G))
    for t in range(8, U.shape[0]):
        U[t] = X[t - 8] - sum(delta[l] * U[t - l] for l in range(1, 9))
    return 10 + U


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("ordenes, s", [((1, 1, 1, 1), 7), ((2, 2, 2, 2), 2), ((0, 1, 2, 0), 4)])
def test_gradiente(ordenes, s, diagonal):
    rng = np.random.default_rng(0)
    p = _Problema(rng.normal(size=(200, 2)), ordenes, s, diagonal)
    x = 0.12 * rng.normal(size=p.largo + 2 * p.previas)
    num = [(p(x + d)[0] - p(x - d)[0]) / 2e-5 for d in 1e-5 * np.eye(x.size)]
    assert np.allclose(p(x)[1], num, atol=1e-8)


def test_innovaciones_deshacen_la_recursion():
    A, M = expandir([PHI], [PHIS], 7), expandir([THE], [THES], 7)
    w = sarma(120)
    e, b = innovaciones(w, A, M), np.zeros_like(w)
    for t in range(8, 120):
        b[t] = w[t] - sum(A[l] @ w[t - l] for l in A) + sum(M[l] @ b[t - l] for l in M)
    assert np.allclose(e, b[8:])


def test_arranque_estimado_con_un_ma_casi_no_invertible():
    """Nivel semanal fijo más ruido, diferenciado: Theta_s = 1 y las innovaciones son el ruido."""
    ruido = np.random.default_rng(4).normal(size=(300, 1))
    w = ruido[7:] - ruido[:-7]
    M = {7: np.array([[0.999]])}
    cero, est = innovaciones(w, {}, M), innovaciones(w, {}, M, np.eye(1), 200)
    error = lambda e: np.mean((e[200:] - ruido[207:]) ** 2)
    assert error(est) < 0.08 and error(cero) > 0.4
    otra = w.copy()
    otra[250:] += 10                                               # causal desde el día m
    assert np.allclose(innovaciones(otra, {}, M, np.eye(1), 200)[:250], est[:250])


def test_recupera_los_operadores():
    w = sarma(12000, [PHI], [PHIS], [THE], [THES], semilla=1, sd=(1.0, 1.0))
    r = estimar(w, (1, 1), (1, 1, 7))
    assert r["convergio"] and np.allclose(r["sigma"], np.eye(2), atol=0.05)
    for c, v in zip(("Phi", "Phi_s", "Theta", "Theta_s"), (PHI, PHIS, THE, THES)):
        assert np.allclose(r[c][0], v, atol=0.12), c


def test_penalizacion_del_ma():
    """-log det(I - F x F): con un score, -log(1 - theta^2); sin tope al acercarse al límite."""
    w = np.random.default_rng(0).normal(size=(200, 1))
    sin, con = (_Problema(w, (0, 0, 1, 0), 7, False, c) for c in (0.0, 4.0))
    for theta in (0.0, 0.5, -0.99):
        x = np.array([theta, 0.0])
        assert np.isclose(con(x)[0] - sin(x)[0], -4 / 200 * np.log(1 - theta**2))
    assert con(np.array([1.0, 0.0]))[0] == _GRANDE


def test_minimizar_acorta_los_pasos_no_permitidos():
    """Mínimo junto a un muro: el primer paso lo cruza y el ajuste sigue."""
    def f(x):
        if x[0] >= 1:
            return _GRANDE, np.zeros(2)
        return (50 * (x[0] - 0.999) ** 2 + (x[1] + 3) ** 2,
                np.array([100 * (x[0] - 0.999), 2 * (x[1] + 3)]))
    x, ok = _minimizar(f, np.array([0.99, 40.0]), 200, tol=1e-10)
    assert ok and np.allclose(x, [0.999, -3], atol=1e-4)
    assert not _minimizar(f, np.array([0.99, 40.0]), 1)[1]


@pytest.mark.parametrize("semilla", [1, 3, 6])
def test_ajuste_reproducible_junto_al_limite(semilla):
    """Una diferencia de más lleva el MA al límite: un cambio de 1e-9 no debe mover el ajuste."""
    rng = np.random.default_rng(semilla)
    w = np.diff(rng.normal(size=(400, 4)) @ rng.normal(size=(4, 4)), axis=0)
    r = [estimar(w * (1 + 1e-9 * v), (1, 1), (1, 0, 7)) for v in (0, rng.normal(size=w.shape))]
    a, b = (innovaciones(w, q["A"], q["M"]) for q in r)
    assert all(q["convergio"] and radio(q["M"]) < 1 for q in r)
    assert (np.sqrt(np.mean((a - b) ** 2, axis=0)) < 0.05 * a.std(axis=0)).all()


def test_diagonal_es_un_sarima_por_score():
    w = sarma(800, [PHI], [PHIS], [THE], [THES])
    r = estimar(w, (1, 1), (1, 1, 7), diagonal=True)
    for j in range(2):
        u = estimar(w[:, [j]], (1, 1), (1, 1, 7))
        for c in ("Phi", "Phi_s", "Theta", "Theta_s"):
            assert np.isclose(r[c][0][j, j], u[c][0][0, 0], atol=2e-3)


@pytest.mark.parametrize("orden, est, rezagos", [((2, 0, 0), (0, 0, 0, 7), [1, 2]),
                                                 ((0, 0, 0), (1, 0, 0, 7), [7])])
def test_sin_ma_es_el_far_por_mco(orden, est, rezagos):
    """(2, 0, 0) es el FAR(2) y (0, 0, 0)(1, 0, 0)_7, el SFAR(1) de Zamani y otros."""
    X = 3 + sarma(400, [PHI], [PHIS]) @ FORMA
    X = X + 0.05 * np.random.default_rng(5).normal(size=X.shape)
    s, f = SARIMAFuncional(DOM, orden, est, 3).ajustar(X[:300]), FARBosq(DOM, rezagos, 3).ajustar(X[:300])
    for i in rezagos:
        assert np.allclose(s.A_[i], f.A_[i], atol=1e-3)
        assert np.allclose(s.nucleo(i), f.nucleo(i), atol=1e-2)
    assert s.m == f.m and np.isclose(s.radio_espectral(), f.radio_espectral(), atol=1e-3)
    for h in (1, 3):
        assert np.allclose(s.predecir(X[300:], h), f.predecir(X[300:], h), atol=1e-2)


def test_diferencias():
    X = np.random.default_rng(0).normal(size=(40, 3)).cumsum(axis=0)
    a = pd.DataFrame(X).diff(7).diff().dropna().to_numpy()
    assert np.allclose(diferenciar(X, coef_diferencia(1, 1, 7)), a)
    # sin AR ni MA, (0, 1, 0) es la persistencia y (0, 1, 0)_7, la ingenua semanal
    X = 5 + np.random.default_rng(1).normal(size=(120, 2)) @ FORMA         # rango 2: sin truncar
    for orden, est, e in (((0, 1, 0), (0, 0, 0, 7), 1), ((0, 0, 0), (0, 1, 0, 7), 7)):
        m = SARIMAFuncional(DOM, orden, est, 2).ajustar(X[:90])
        n = Ingenuo(DOM, e).ajustar(X[:90])
        for h in (1, 3, 9):
            assert np.allclose(m.predecir(X[90 - m.m:], h), n.predecir(X[90 - n.m:], h))


def test_pronostica_una_serie_integrada(estacional):
    X, n = estacional, 560
    m = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), 2).ajustar(X[:n])
    assert np.allclose(np.diag(m.Theta_[0]), [0.5, 0.3], atol=0.15) and m.radio_ma() < 1
    e = m.residuos(X[n - m.m:])                                    # innovación: ruido (1, 0.5)
    assert np.isclose(np.mean(e**2 @ DOM.w), 1.25, rtol=0.25)
    assert np.mean(e**2) < 0.8 * np.mean(FARBosq(DOM, [1, 7], 2).ajustar(X[:n]).residuos(X[n - 7:])**2)
    assert m.m <= n // 4 + 8


def test_no_usa_curvas_futuras_y_se_alinea(estacional):
    X, n = estacional, 560
    m = SARIMAFuncional(DOM, (1, 0, 1), (0, 1, 1, 7), 2).ajustar(X[:n])
    Y = X.copy()
    Y[n + 20:] += 50
    bloque = slice(n - m.m, None)
    a, b = m.predecir(X[bloque], 2), m.predecir(Y[bloque], 2)
    assert a.shape == (X.shape[0] - n + 1, G)
    assert np.allclose(a[:21], b[:21]) and not np.allclose(a[21], b[21])


def test_exogenas(estacional):
    X, n, T = estacional, 560, estacional.shape[0]
    marca = pd.DataFrame({"marca": (np.random.default_rng(2).random(T) < 0.1).astype(float)})
    beta = 4 * DOM.tau
    Y = X + marca.to_numpy() * beta
    m = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), 2).ajustar(Y[:n], exogenas=marca[:n])
    assert np.abs(m.coef_exogenas_[0] - beta).max() < 1
    s = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), 2).ajustar(Y[:n])
    ev = evaluar_modelos({"con": m, "sin": s}, Y, n, DOM, (1, 2), exogenas=marca)["tabla"]
    rmse = ev.query("h == 1 and banda == 'puntual'").set_index("modelo")["rmse_f"]
    assert rmse["con"] < 0.9 * rmse["sin"]
    # el día de la semana desaparece al diferenciar con s = 7: no aporta ni rompe
    Z = exogenas_calendario(pd.date_range("2022-01-01", periods=T))
    c = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), 2).ajustar(X[:n], exogenas=Z[:n])
    assert np.allclose(c.coef_exogenas_, 0)


def test_contrato_y_seleccion(estacional):
    X, n = estacional, 560
    arg, sel = seleccionar_sarima(X[:n], DOM, [(1, 0, 0), (0, 1, 1)], [(1, 0, 0, 7), (0, 1, 1, 7)],
                                  (1, 2))
    assert (arg["orden"], arg["estacional"]) == ((0, 1, 1), (0, 1, 1, 7)) and len(sel.errores) == 8
    m = SARIMAFuncional(DOM, **arg).ajustar(X[:n], seleccion=sel)
    r = m.resumen()
    assert r["metodo"] == "sarima" and r["criterio"] == "prediccion" and r["orden"] == (0, 1, 1)
    assert list(m.tabla_validacion().columns) == ["componentes", "orden", "estacional", "rmse_val"]
    assert repr(m).startswith("SARIMAFuncional((0, 1, 1)(0, 1, 1)_7")
    otra = pickle.loads(pickle.dumps(m))
    assert np.array_equal(otra.residuos(X), m.residuos(X))
    a = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), max_componentes=3).ajustar(X[:n])
    assert a.d_ in (1, 2, 3) and a.seleccion_.criterio == "prediccion"
    v = SARIMAFuncional(DOM, (0, 1, 1), (0, 1, 1, 7), 0.99).ajustar(X[:n])
    assert v.d_ == 2 and np.isfinite(v.seleccion_.rmse_val)


def test_seleccion_en_dos_pasos_y_en_procesos(estacional):
    X = estacional[:260]
    kw = dict(ordenes=[(1, 0, 0), (0, 1, 1)], estacionales=[(1, 0, 0, 7), (0, 1, 1, 7)], componentes=(1, 2, 3))
    arg, sel = seleccionar_sarima(X, DOM, **kw, k_ordenes=2)
    todo, junta = seleccionar_sarima(X, DOM, **kw)
    assert len(sel.errores) <= 4 + 2 and all(np.isclose(e, junta.errores[c]) for c, e in sel.errores.items())
    primero = {c: e for c, e in sel.errores.items() if c[0] == 2}
    assert (arg["orden"], arg["estacional"]) == min(primero, key=primero.get)[1:]
    par = seleccionar_sarima(X, DOM, **kw, k_ordenes=2, procesos=2)
    assert par[0] == arg and par[1].errores == sel.errores


def test_argumentos_invalidos():
    for kw in (dict(orden=(1, 0)), dict(orden=(-1, 0, 0)), dict(estacional=(1, 0, 0, 1)),
               dict(operadores="otro"), dict(componentes=0), dict(max_componentes=0)):
        with pytest.raises(ValueError):
            SARIMAFuncional(DOM, **kw)
    X = np.random.default_rng(0).normal(size=(40, G))
    with pytest.raises(ValueError):
        SARIMAFuncional(DOM, (3, 0, 0), (1, 0, 0, 7), 10).ajustar(X)       # más coeficientes que datos
    with pytest.raises(RuntimeError):
        SARIMAFuncional(DOM).predecir(X)


def test_radio():
    assert radio({}) == 0 and np.isclose(radio({7: np.eye(2) * 0.5}), 0.5 ** (1 / 7))
