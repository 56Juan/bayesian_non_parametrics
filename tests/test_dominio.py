import numpy as np
import pytest

from model_times_series_fd.fit.metricas import evaluar, mpiw, rmse_f
from model_times_series_fd.models.far.far_bosq import FARBosq, ajustar_bosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.utils.quadrature import Dominio, como_dominio, pesos_normalizados

TAU = np.linspace(0, 1, 101)
V = 1.0 + 4.0 * (TAU > 0.7)                      # el tramo final pesa 5 veces mas


def curvas(T=400, seed=0):
    rng = np.random.default_rng(seed)
    xi = np.zeros((T, 2))
    for t in range(1, T):
        xi[t] = 0.5 * xi[t - 1] + rng.standard_normal(2)
    base = np.vstack([np.sqrt(2) * np.sin(np.pi * TAU), np.sqrt(2) * np.cos(2 * np.pi * TAU)])
    return 1.0 + xi @ base + 0.05 * rng.standard_normal((T, TAU.size))


def test_dominio_trae_los_mismos_pesos():
    d = Dominio(TAU, V)
    assert np.allclose(d.w, pesos_normalizados(TAU, V))
    assert np.isclose(d.w.sum(), 1.0)
    assert como_dominio(d) is d


def test_metricas_con_dominio_igualan_tau_mas_pesos():
    X = curvas()
    obs, pred = X[1:], X[:-1]
    d = Dominio(TAU, V)
    assert np.isclose(rmse_f(obs, pred, d), rmse_f(obs, pred, TAU, V))
    assert not np.isclose(rmse_f(obs, pred, d), rmse_f(obs, pred, TAU))
    assert np.isclose(mpiw(pred - 1, pred + 1, d), mpiw(pred - 1, pred + 1, TAU, V))
    assert evaluar(obs, pred, d)["rmse_f"] == rmse_f(obs, pred, d)


def test_no_se_acepta_ponderacion_doble():
    d = Dominio(TAU, V)
    with pytest.raises(ValueError):
        pesos_normalizados(d, V)
    with pytest.raises(ValueError):
        rmse_f(np.zeros((2, 101)), np.zeros((2, 101)), d, V)
    with pytest.raises(ValueError):
        FactoresPredictivos(d, 2, pesos_tau=V)


def test_modelos_exponen_y_usan_el_mismo_dominio():
    X = curvas()
    d = Dominio(TAU, V)
    for m in (FARBosq(d, 1, 2).ajustar(X), FARBosq(d, [1, 2], 2).ajustar(X)):
        assert m.dominio is d and np.array_equal(m.w, d.w)
        pred = m.predecir(X[:-1])
        n = pred.shape[0]
        assert np.isclose(rmse_f(X[-n:], pred, m.dominio), rmse_f(X[-n:], pred, TAU, V))


def test_ponderar_cambia_el_ajuste():
    X = curvas()
    a = FARBosq(TAU, 1, 1).ajustar(X)
    b = FARBosq(Dominio(TAU, V), 1, 1).ajustar(X)
    assert not np.allclose(np.abs(a.autofunciones_), np.abs(b.autofunciones_), atol=1e-3)


def test_selectores_aceptan_dominio():
    X = curvas()
    d = Dominio(TAU, V)
    m = ajustar_bosq(X, d, [1, 2], "prediccion", max_componentes=2)
    assert m.d_ in (1, 2) and m.dominio is d


def test_ponderaciones_invalidas():
    with pytest.raises(ValueError):
        Dominio(TAU, V[:-1])
    with pytest.raises(ValueError):
        Dominio(TAU, -V)
