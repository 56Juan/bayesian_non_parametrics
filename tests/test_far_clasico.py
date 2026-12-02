import numpy as np
import pytest

from model_times_series_fd.fit.metricas import (
    METRICAS_A, METRICAS_B, evaluar, mpiw, picp, picp_simultaneo, rmse_f)
from model_times_series_fd.models.far_clasico import FAR1Bosq, seleccionar_p

TAU = np.linspace(0, 1, 101)
K = 4
A_VERDAD = np.array([[0.6, 0.2, 0.0, 0.0],
                     [0.1, 0.4, 0.15, 0.0],
                     [0.0, 0.1, 0.3, 0.1],
                     [0.0, 0.0, 0.1, 0.2]])
SIGMA = np.array([1.0, 0.7, 0.5, 0.3])
BASE = np.sqrt(2) * np.cos(np.pi * np.outer(np.arange(1, K + 1), TAU))   # (K, G)
MU = np.sin(2 * np.pi * TAU) + 1.0


def simular(T, seed=0, ruido=0.05):
    rng = np.random.default_rng(seed)
    xi = np.zeros((T + 200, K))
    for t in range(1, T + 200):
        xi[t] = A_VERDAD @ xi[t - 1] + SIGMA * rng.standard_normal(K)
    xi = xi[200:]
    X = MU + xi @ BASE + ruido * rng.standard_normal((T, TAU.size))
    return X, xi


@pytest.fixture(scope="module")
def datos():
    X, xi = simular(3000)
    return X[:2400], X[2400:], xi[2400:]


def test_autofunciones_ortonormales(datos):
    m = FAR1Bosq(TAU, 4).ajustar(datos[0])
    G = (m.v_ * m.w) @ m.v_.T
    assert np.allclose(G, np.eye(4), atol=1e-10)


def test_media_es_la_de_entrenamiento(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, 4).ajustar(ent)
    A0, mu0 = m.A_.copy(), m.mu_.copy()
    m.predecir(prueba)
    assert np.array_equal(m.mu_, ent.mean(axis=0))
    assert np.array_equal(m.A_, A0) and np.array_equal(m.mu_, mu0)


def test_reconstruccion_mejora_con_p(datos):
    errs = [FAR1Bosq(TAU, p).ajustar(datos[0]).error_reconstruccion(datos[1])
            for p in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(errs, errs[1:]))


def test_recupera_el_predictor_oraculo(datos):
    ent, prueba, xi = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    pred = m.predecir(prueba[:-1])
    oraculo = MU + (xi[:-1] @ A_VERDAD.T) @ BASE
    sobre = rmse_f(prueba[1:], pred, TAU)
    optimo = rmse_f(prueba[1:], oraculo, TAU)
    assert sobre <= 1.05 * optimo
    assert abs(m.radio_espectral() - np.max(np.abs(np.linalg.eigvals(A_VERDAD)))) < 0.05


def test_gana_a_la_media_y_a_la_persistencia(datos):
    ent, prueba, _ = datos
    pred = FAR1Bosq(TAU, K).ajustar(ent).predecir(prueba[:-1])
    obs = prueba[1:]
    assert rmse_f(obs, pred, TAU) < rmse_f(obs, np.tile(ent.mean(0), (len(obs), 1)), TAU)
    assert rmse_f(obs, pred, TAU) < rmse_f(obs, prueba[:-1], TAU)


def test_yw_y_mco_coinciden_aprox(datos):
    a = FAR1Bosq(TAU, K, metodo="yw").ajustar(datos[0]).A_
    b = FAR1Bosq(TAU, K, metodo="mco").ajustar(datos[0]).A_
    assert np.allclose(a, b, atol=0.02)


def test_directo_e_iterado(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    assert np.allclose(m.predecir(prueba, 1, "iterado"), m.predecir(prueba, 1, "directo"))
    it, di = m.predecir(prueba[:-2], 2, "iterado"), m.predecir(prueba[:-2], 2, "directo")
    r_it, r_di = rmse_f(prueba[2:], it, TAU), rmse_f(prueba[2:], di, TAU)
    assert abs(r_it - r_di) / r_it < 0.02


def test_residuos_sin_estructura(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    e = m.residuos(prueba)
    xi = m.proyectar(e + m.mu_)
    r1 = [np.corrcoef(xi[1:, k], xi[:-1, k])[0, 1] for k in range(K)]
    assert np.max(np.abs(r1)) < 0.15


def test_intervalos_puntuales_cubren_cerca_del_nominal(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    pred, li, ls = m.intervalos(prueba[:-1], nivel=0.95)
    assert np.all(ls >= li) and np.allclose(pred, m.predecir(prueba[:-1]))
    assert 0.93 <= picp(prueba[1:], li, ls) <= 0.97


def test_intervalos_simultaneos_cubren_la_curva(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    _, li, ls = m.intervalos(prueba[:-1], nivel=0.90, tipo="simultaneo")
    _, lp, up = m.intervalos(prueba[:-1], nivel=0.90, tipo="puntual")
    assert picp_simultaneo(prueba[1:], li, ls) >= 0.85
    assert picp_simultaneo(prueba[1:], li, ls) > picp_simultaneo(prueba[1:], lp, up)


def test_intervalos_mas_anchos_con_mayor_nivel_y_evaluar(datos):
    ent, prueba, _ = datos
    m = FAR1Bosq(TAU, K).ajustar(ent)
    p, l80, u80 = m.intervalos(prueba[:-1], nivel=0.80)
    _, l99, u99 = m.intervalos(prueba[:-1], nivel=0.99)
    assert mpiw(l99, u99, TAU) > mpiw(l80, u80, TAU)
    r = evaluar(prueba[1:], p, TAU, l80, u80, nivel=0.80)
    assert set(r) == set(METRICAS_A + METRICAS_B)
    with pytest.raises(ValueError):
        m.intervalos(prueba, tipo="otro")


def test_seleccion_de_p_evita_componentes_de_ruido():
    X, _ = simular(1500, seed=3)
    p, errores = seleccionar_p(X, TAU, p_max=8)
    assert 3 <= p <= 4
    assert errores[8] > errores[p]


def test_validaciones():
    X, _ = simular(50)
    with pytest.raises(ValueError):
        FAR1Bosq(TAU, 60).ajustar(X)
    with pytest.raises(ValueError):
        FAR1Bosq(TAU, 2, metodo="otro")
    with pytest.raises(RuntimeError):
        FAR1Bosq(TAU, 2).predecir(X)
