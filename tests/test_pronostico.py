import numpy as np
import pytest

from model_times_series_fd.models.far.far_bosq import FAR1Bosq, FARp
from model_times_series_fd.pipelines.pronostico import alinear, pronostico_modelo, referencias

TAU = np.linspace(0, 1, 24)


class Oraculo:
    """Modelo falso: 'pronostica' devolviendo el indice de fila del origen."""
    m = 2

    def predecir(self, X, h, modo):
        return X[self.m - 1:]


def test_alineacion_por_dia_objetivo():
    n, i_ini = 50, 30
    X = np.arange(n, dtype=float)[:, None] * np.ones((1, TAU.size))
    for h in (1, 2, 3):
        pred, _, _ = pronostico_modelo(Oraculo(), X, i_ini, h)
        objetivo = np.arange(i_ini, n)
        assert np.array_equal(pred[:, 0], objetivo - h)    # origen = dia objetivo - h
        assert np.array_equal(referencias(X, i_ini, h)["persistencia"][:, 0], objetivo - h)


def test_con_modelos_reales_y_sin_futuro():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, TAU.size)).cumsum(axis=1) * 0.1
    for m in (FAR1Bosq(TAU, 3).ajustar(X[:150]), FARp(TAU, 2, componentes=3).ajustar(X[:150])):
        for h in (1, 2):
            p0, li, ls = pronostico_modelo(m, X, 150, h, nivel=0.9)
            assert p0.shape == (50, TAU.size) and np.all(ls >= li)
            Y = X.copy()
            Y[160:] += 9.0                                 # altera desde el dia 160
            p1, _, _ = pronostico_modelo(m, Y, 150, h)
            k = 160 - 150 + h                             # primer objetivo cuyo origen ve el cambio
            assert np.allclose(p0[:k], p1[:k]) and not np.allclose(p0[k:], p1[k:])


def test_historia_insuficiente():
    with pytest.raises(ValueError):
        alinear(10, 1, 2, 1)
