"""Correlaciones escalares y funcionales: valores conocidos, bandas y gráficos."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis.correlacion import (autocorrelacion, autocorrelacion_parcial,
                                                        banda_facf, caracteristicas,
                                                        correlacion_rezagada, facf, fpacf,
                                                        resumenes_diarios, rezagos_candidatos)
from model_times_series_fd.graphics import correlacion as graf
from model_times_series_fd.utils.quadrature import Dominio

G = 12
DOM = Dominio(np.arange(1, G + 1) / G)


def far(T, coef: dict, semilla=0):
    """Curvas con X_t = Σ coef[h] X_{t-h} + ruido suave."""
    rng = np.random.default_rng(semilla)
    B = np.stack([np.ones(G), np.cos(2 * np.pi * DOM.tau), np.sin(2 * np.pi * DOM.tau)])
    X = rng.normal(size=(T + 100, 3)) @ B
    for t in range(max(coef, default=0), T + 100):
        X[t] += sum(c * X[t - h] for h, c in coef.items())
    return X[100:]


def test_acf_y_pacf_de_un_ar():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(2, x.size):
        x[t] = 0.5 * x[t - 1] + 0.3 * x[t - 2] + rng.normal()
    r, p = autocorrelacion(x, 5), autocorrelacion_parcial(x, 5)
    y = x - x.mean()
    assert np.allclose(r, [y[h:] @ y[:y.size - h] / (y @ y) for h in range(6)])
    assert r[1] == pytest.approx(0.5 / 0.7, abs=0.03) and p[1] == pytest.approx(r[1])
    assert p[2] == pytest.approx(0.3, abs=0.03) and np.abs(p[3:]).max() < 0.03


def test_pacf_resuelve_yule_walker():
    x = np.random.default_rng(1).normal(size=300).cumsum()
    r, p = autocorrelacion(x, 6), autocorrelacion_parcial(x, 6)
    for h in range(1, 7):
        R = r[np.abs(np.subtract.outer(np.arange(h), np.arange(h)))]
        assert p[h] == pytest.approx(np.linalg.solve(R, r[1:h + 1])[-1])


def test_correlacion_rezagada():
    X = far(200, {1: 0.6})
    D = pd.DataFrame(X)
    for h in (0, 1, 3):
        M = correlacion_rezagada(X, h)
        assert M[2, 5] == pytest.approx(np.corrcoef(X[h:, 2], X[:200 - h, 5])[0, 1])
        assert np.allclose(correlacion_rezagada(X, h, solo_diagonal=True), np.diag(M))
        assert np.allclose(correlacion_rezagada(D, h), M)
    with pytest.raises(ValueError):
        correlacion_rezagada(X, 199)


def test_resumenes_diarios():
    X = np.vstack([np.full(G, 3.0), np.arange(G, dtype=float)])
    R = resumenes_diarios(X, DOM, ["2024-01-01", "2024-01-02"])
    assert R["nivel"].iloc[0] == pytest.approx(3) and R["desviacion"].iloc[0] == pytest.approx(0)
    assert R.iloc[1][["minimo", "maximo", "primero", "ultimo"]].tolist() == [0, 11, 0, 11]


def test_facf_de_curvas_constantes_es_la_acf_escalar():
    x = np.random.default_rng(2).normal(size=400)
    x[1:] += 0.7 * x[:-1]
    X = np.repeat(x[:, None], G, axis=1)
    assert np.allclose(facf(X, DOM, 8), np.abs(autocorrelacion(x, 8)[1:]))


def test_fpacf_distingue_el_orden():
    X = far(3000, {1: 0.6})
    f, p, b = facf(X, DOM, 5), fpacf(X, DOM, 5, 3), banda_facf(X, DOM)
    assert f[2] > 5 * b and p[1] == pytest.approx(f[1])          # la simple decae, la parcial corta
    assert (p[2:] < 1.3 * b).all()
    p7 = fpacf(far(3000, {7: 0.6}), DOM, 9, 3)
    assert p7.idxmax() == 7 and p7.drop(7).max() < 0.1


def test_fpacf_de_curvas_constantes_es_la_pacf_escalar():
    x = np.random.default_rng(3).normal(size=4000)
    for t in range(2, x.size):
        x[t] += 0.5 * x[t - 1] - 0.4 * x[t - 2]
    p = fpacf(np.repeat(x[:, None], G, axis=1), DOM, 5, 1)
    assert np.allclose(p, np.abs(autocorrelacion_parcial(x, 5)[1:]), atol=0.01)


def test_banda_cubre_bajo_ruido_blanco():
    fuera = [facf(X, DOM, 5) > banda_facf(X, DOM)
             for X in (far(200, {}, s) for s in range(300))]
    assert 0.03 < np.mean(fuera) < 0.07                           # nominal 0.05


def test_validaciones():
    X = far(60, {})
    for f in (lambda: facf(X, DOM, 60), lambda: fpacf(X, DOM, 14, 5), lambda: fpacf(X, DOM, 3, 0),
              lambda: banda_facf(X, DOM, 1.0), lambda: autocorrelacion(np.ones(9), 2)):
        with pytest.raises(ValueError):
            f()


def test_caracteristicas_y_candidatos():
    T = 730
    u = pd.date_range("2024-01-01", periods=T)
    X = far(T, {}) * 0.1 + (u.dayofweek.to_numpy() >= 5)[:, None] * 3.0
    c = caracteristicas(X, DOM, u)
    assert c["dias"] == T and c["var_semanal"] > 0.9 and c["var_mensual"] < 0.1
    t = rezagos_candidatos(far(1500, {7: 0.6}), DOM, 10, 3)
    assert t.loc[7, ["escalar", "funcional"]].all()
    assert t["fpacf"].idxmax() == 7 and t["fpacf"].drop(7).max() < t.loc[7, "fpacf"] / 4
    assert not t.loc[8:, "funcional"].any()                       # sobre el orden real, bajo la banda


def test_graficos():
    X = far(300, {1: 0.5})
    R = resumenes_diarios(X, DOM)
    assert len(graf.correlacion_resumenes(R, (0, 1, 7))) == 3
    ax = graf.acf_pacf({"cruda": R}, ("nivel", "ultimo"), 10)
    alto = [p.get_height() for p in ax[0, 1].patches]
    assert ax.shape == (2, 2) and np.allclose(alto, autocorrelacion_parcial(R["nivel"], 10)[1:])
    ax = graf.facf_fpacf({"a": X, "b": X}, DOM, 6, 3)
    assert np.allclose([p.get_height() for p in ax[0].patches[:6]], facf(X, DOM, 6))
    ax = graf.superficies(X, DOM.tau, (0, 1))
    assert np.allclose(ax[1].images[0].get_array(), correlacion_rezagada(X, 1))
    ax = graf.mapa_rezago_tau({"a": X}, DOM.tau, 5)
    assert np.allclose(ax[0].images[0].get_array()[2], correlacion_rezagada(X, 3, True))
    graf.acf_puntos(X, 4)
    plt.close("all")
