import numpy as np
import pytest

from model_times_series_fd.bases.bsplines import BaseBSpline
from model_times_series_fd.bases.fourier import BaseFourier
from model_times_series_fd.bases.suavizado import elegir_K
from model_times_series_fd.utils.quadrature import Dominio

TAU = np.linspace(0, 1, 48)


def test_bspline_reproduce_polinomios_de_su_grado():
    b = BaseBSpline(TAU, 8)
    x = 1 - 2 * TAU + 3 * TAU**3
    assert np.allclose(b.suavizar(x), x, atol=1e-10)
    assert np.allclose(b.Phi.sum(axis=1), 1.0)               # particion de la unidad


def test_bspline_gram_banda_no_identidad():
    G = BaseBSpline(TAU, 10).gram_
    assert not np.allclose(G, np.diag(np.diag(G)))
    assert np.allclose(np.triu(G, 4), 0)                     # banda de ancho grado


def test_fourier_casi_ortonormal_y_reproduce_armonicos():
    f = BaseFourier(TAU, 7)
    assert np.allclose(f.gram_, np.eye(7), atol=0.05)
    s = (TAU - TAU[0]) / f.periodo
    x = 0.5 + np.cos(2 * np.pi * 2 * s) - 0.3 * np.sin(2 * np.pi * 3 * s)
    assert np.allclose(f.suavizar(x), x, atol=1e-10)


def test_fourier_error_de_borde_con_rampa():
    rampa = np.atleast_2d(TAU)
    assert BaseFourier(TAU, 9).error_l2(rampa) > 10 * BaseBSpline(TAU, 9).error_l2(rampa)


def test_suavizado_es_por_curva_y_lineal():
    b = BaseBSpline(TAU, 8)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, TAU.size))
    S = b.suavizar(X)
    assert np.allclose(S[2], b.suavizar(X[2]))               # sin mezcla entre dias
    assert np.allclose(b.suavizar(2 * X), 2 * S)


def test_elegir_K_detecta_la_senal():
    rng = np.random.default_rng(1)
    verdad = np.sin(2 * np.pi * TAU)[None, :] * rng.standard_normal((200, 1))
    X = verdad + 0.1 * rng.standard_normal((200, TAU.size))
    K, tabla = elegir_K(X, lambda K: BaseBSpline(TAU, K), range(4, 40))
    assert 5 <= K <= 15
    assert tabla[K] < tabla[39]


def test_dominio_y_validaciones():
    d = Dominio(TAU, 1 + TAU)
    assert BaseBSpline(d, 8).dominio is d
    with pytest.raises(ValueError):
        BaseFourier(TAU, 6)
    with pytest.raises(ValueError):
        BaseBSpline(TAU, 3)
    with pytest.raises(ValueError):
        BaseBSpline(TAU, 60)
    assert BaseBSpline(TAU, 48).gcv(np.zeros((1, 48))) == float("inf")


def test_penalizacion_del_gcv():
    X = np.random.default_rng(0).normal(size=(30, 48)).cumsum(axis=1)
    b = BaseBSpline(TAU, 12)
    e, r = b.error_l2(X) ** 2, 12 / 48
    assert np.isclose(b.gcv(X), e / (1 - r) ** 2) and np.isclose(b.gcv(X, 0.5), e / (1 - 0.5 * r) ** 2)
    assert np.isclose(b.gcv(X, 0), e) and b.gcv(X, 4) == float("inf")
    K = [elegir_K(X, lambda k: BaseBSpline(TAU, k), range(4, 40), g)[0] for g in (1.5, 1, 0.5, 0)]
    assert K == sorted(K) and K[0] < K[-1] == 39               # menos castigo, más funciones
    for f in (lambda: b.gcv(X, -1), lambda: elegir_K(X, lambda k: BaseBSpline(TAU, k), [5], -1)):
        with pytest.raises(ValueError, match="penalizacion"):
            f()
