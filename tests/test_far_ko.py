import numpy as np
import pytest

from model_times_series_fd.fit.metricas import rmse_f
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores

TAU = np.linspace(0, 1, 40)
E_RUIDO = np.sqrt(2) * np.sin(np.pi * TAU)             # mucha varianza, sin dinamica
E_SENAL = np.sqrt(2) * np.sin(3 * np.pi * TAU)         # poca varianza, AR fuerte


def simular(T=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros(T)
    for t in range(1, T):
        a[t] = 0.9 * a[t - 1] + 0.3 * rng.standard_normal()
    b = 2.0 * rng.standard_normal(T)
    X = 0.5 + np.outer(b, E_RUIDO) + np.outer(a, E_SENAL) + 0.02 * rng.standard_normal((T, TAU.size))
    return X, a


@pytest.fixture(scope="module")
def datos():
    X, a = simular()
    return X[:1500], X[1500:], a[1500:]


def test_factor_predictivo_gana_donde_la_fpca_falla(datos):
    ent, prueba, _ = datos
    obs = prueba[1:]
    ko = FactoresPredictivos(TAU, k=1, alpha=1e-3).ajustar(ent)
    far = FARBosq(TAU, 1, 1).ajustar(ent)              # la FPCA toma la direccion ruidosa
    r_ko = rmse_f(obs, ko.predecir(prueba[:-1]), TAU)
    r_far = rmse_f(obs, far.predecir(prueba[:-1]), TAU)
    assert r_ko < 0.97 * r_far
    d = ko.direcciones_[0]
    cos = abs(np.sum(d * E_SENAL * ko.w)) / np.sqrt(np.sum(d**2 * ko.w))
    assert cos > 0.95                                            # el factor es la direccion con dinamica


def test_cerca_del_oraculo(datos):
    ent, prueba, a = datos
    ko = FactoresPredictivos(TAU, k=1, alpha=1e-3).ajustar(ent)
    oraculo = 0.5 + np.outer(0.9 * a[:-1], E_SENAL)
    assert rmse_f(prueba[1:], ko.predecir(prueba[:-1]), TAU) <= 1.03 * rmse_f(prueba[1:], oraculo, TAU)
    assert abs(ko.radio_espectral() - 0.9) < 0.05


def test_convenciones_compatibles_con_farbosq(datos):
    ent, prueba, _ = datos
    ko = FactoresPredictivos(TAU, k=2, alpha=1e-2, rezagos=2).ajustar(ent)
    p = ko.predecir(prueba)
    assert p.shape == (len(prueba) - 1, TAU.size)
    assert np.allclose(ko.predecir(prueba, 1, "iterado"), ko.predecir(prueba, 1, "directo"))
    pred, li, ls = ko.intervalos(prueba, nivel=0.9)
    assert np.all(ls >= li) and np.allclose(pred, p)
    Y = prueba.copy()
    Y[50:] += 3.0
    assert np.allclose(ko.predecir(Y)[:49], p[:49])            # sin futuro


def test_seleccion_y_validaciones(datos):
    ent = datos[0]
    el, tab = seleccionar_factores(ent, TAU, ks=(1, 2), alphas=(1e-3, 1.0))
    assert el["k"] in (1, 2) and len(tab.errores) == 4 and tab.parametros == ("k", "alpha")
    with pytest.raises(ValueError):
        FactoresPredictivos(TAU, k=0)
    with pytest.raises(RuntimeError):
        FactoresPredictivos(TAU).predecir(ent)
