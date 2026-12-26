"""Los gráficos dibujan lo que reciben: se revisan los datos de las líneas, no la estética."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.graphics import (bosq, cca, descriptivo, etapas, ko, rodante)
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import FARCanonico, seleccionar_canonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.pipelines.etapas import comparar_bases, evaluar_modelos
from model_times_series_fd.utils.quadrature import Dominio

G, T, I = 12, 120, 80
DOM = Dominio(np.arange(1, G + 1) / G)
U = pd.date_range("2024-01-01", periods=T)


@pytest.fixture(autouse=True)
def cerrar():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def X():
    rng = np.random.default_rng(0)
    X = np.zeros((T, G))
    for t in range(1, T):
        X[t] = 0.5 * X[t - 1] + rng.normal() + np.cos(2 * np.pi * DOM.tau) * rng.normal() + 0.2 * rng.normal(size=G)
    return X + 10


@pytest.fixture(scope="module")
def ev(X):
    mods = {"bosq": FARBosq(DOM, [1], 2), "ko": FactoresPredictivos(DOM, 2, 1e-2, [1]),
            "persistencia": Ingenuo(DOM)}
    return evaluar_modelos({k: m.ajustar(X[:I]) for k, m in mods.items()}, X, I, DOM, (1, 2), w=10)


def ys(ax):
    return [np.asarray(l.get_ydata(), dtype=float) for l in ax.lines]


def dibuja(ax, y):
    return any(v.shape == np.shape(y) and np.allclose(v, y, equal_nan=True) for v in ys(ax))


def test_descriptivo():
    df = pd.DataFrame({"a": np.arange(96.0), "b": np.arange(96.0) ** 2 + 1},
                      index=pd.date_range("2024-01-01", periods=96, freq="1h"))
    df.iloc[10:20, 0] = np.nan
    descriptivo.serie_cruda(df)
    ejes = [a for a in plt.gcf().axes if a.lines]
    assert len(ejes) == 2 and dibuja(ejes[0], df["a"])
    descriptivo.histogramas(df)
    descriptivo.histogramas(df[["b"]], log=True, metodo="mad")


def test_rodante(X):
    ax = rodante.nivel_en_el_tiempo(X, DOM.tau, U, np.arange(T) < 3, ventana=7)
    assert dibuja(ax, X @ DOM.w)
    assert dibuja(rodante.perfil_intradia(X, DOM.tau), X.mean(axis=0))
    ax = rodante.autocorrelacion_nivel(X, DOM.tau, 5)
    y = X @ DOM.w - (X @ DOM.w).mean()
    assert np.isclose(ax.patches[0].get_height(), y[1:] @ y[:-1] / (y @ y))
    axes = rodante.distribucion_valores(X - 10)
    assert "no definido" in axes[1].get_title()


def test_etapas_de_evaluacion(X, ev):
    etapas.curvas_y_nivel(X, DOM.tau, U, I)
    ax = etapas.error_por_K(comparar_bases(X[:I], DOM, (3, 5), bases=("fourier", "bspline")))
    assert all(float(k).is_integer() for k in ax.get_xticks())                 # K es entero
    etapas.nucleo(FARBosq(DOM, [1], 2).ajustar(X[:I]), ponderar=True)
    etapas.metricas_por_horizonte(ev)
    pred = ev["pronosticos"][("bosq", 1, "puntual")][0]
    ax = etapas.pronostico_en_secuencia(ev, "bosq", U, DOM.tau, dias=3, desde=2)
    assert dibuja(ax, X[I + 2:I + 5].ravel()) and dibuja(ax, pred[2:5].ravel())
    v = ev["ventanas"]
    v = v[(v.modelo == "bosq") & (v.h == 1) & (v.banda == "puntual")]
    assert dibuja(etapas.metrica_en_ventanas(ev, ["bosq"], U), v["rmse_f"])
    P = ev["perdidas"]
    assert dibuja(etapas.perdida_acumulada(ev, "bosq", ["ko"], U), np.cumsum(P[("bosq", 1)] - P[("ko", 1)]))


def test_serie_funcional(X):
    Xs = X + 1
    ax = etapas.serie_funcional(X, Xs, DOM.tau, U, desde="2024-01-05", dias=3)
    assert dibuja(ax[0], X[4]) and dibuja(ax[0], Xs[6]) and not dibuja(ax[0], X[7])
    curvas = ax[1].collections[0].get_segments()
    assert np.allclose(sorted(c[0, 1] for c in curvas), sorted(Xs[:, 0]))
    with pytest.raises(ValueError):
        etapas.serie_funcional(X, Xs, DOM.tau, U, desde="2030-01-01")


def test_mapa_y_reparto_del_error():
    filas = pd.MultiIndex.from_product([(1, 7), ("persistencia", "FAR", "FAR KO"), ("splinet", "tramos")],
                                       names=["h", "modelo", "base"])
    t = pd.DataFrame({"relativo": [1, 1, 0.5, 0.6, 2.0, 0.7] * 2, "pct_base": 25.0,
                      "picp": [0.95, 0.9, 0.8, 0.94, 0.99, 0.7] * 2}, filas)
    orden = {"persistencia": {"": "persistencia"}, "FAR": {"clásico": "FAR", "KO": "FAR KO"}}
    for metrica, mejor in (("relativo", "0.5000"), ("picp", "0.9500")):
        ax = etapas.mapa_metricas(t, orden, metrica, *((1.0, 0.5) if metrica == "relativo" else (0.95, 0.1, False)))
        assert len(ax) == 2 and [e.get_text() for e in ax[0].get_yticklabels()] == ["", "clásico", "KO"]
        assert [x.get_text() for x in ax[0].texts if x.get_fontweight() == "bold"
                and x.get_text() not in orden] == [mejor]
    sin = {"FAR": orden["FAR"]}                            # los intervalos van sin la persistencia
    for a, primero in (("mejor", "1.00"), ("persistencia", "0.50")):
        ax = etapas.mapa_metricas(t, sin, "relativo", relativo_a=a, decimales=2)
        assert ax[0].texts[0].get_text() == primero
    ax = etapas.error_base_y_modelo(t, orden, 1, limite=1.2)
    anchos = [b.get_width() for b in ax[0].patches]
    assert np.allclose(anchos, [0.25, 0.0625, 1.0, 0.75, 0.1875, 3.0])
    assert "llega a 4.0" in ax[0].texts[2].get_text()


def test_error_en_el_tiempo():
    fechas = pd.date_range("2024-01-01", periods=70)
    ev = {"i_ini": 10, "perdidas": {("a", 1): np.arange(60.0)}}
    y = etapas.error_en_el_tiempo(ev, ["a"], fechas).lines[0].get_ydata()
    assert np.allclose(y, [np.sqrt(np.arange(21).mean()), np.sqrt(np.arange(21, 50).mean()),
                           np.sqrt(np.arange(50, 60).mean())])


def test_diagnostico_de_los_far(X):
    m = FARBosq(DOM, [1], max_componentes=5).ajustar(X[:I])
    err = m.seleccion_.errores
    assert dibuja(bosq.curva_validacion({"Bosq_1": err}, K=5), list(err.values()))
    axes = bosq.espectro_fpca({"": m.autovalores_}, varianza=0.95)
    assert len(axes[0].lines) >= 1
    _, s = seleccionar_factores(X[:I], DOM, (1, 2), (1e-2, 1.0))
    ko.mapa_validacion(s, elegido=(1, 1.0), rango=2)
    k = FactoresPredictivos(DOM, 2, 1e-2, [1, 2]).ajustar(X[:I])
    assert dibuja(ko.factores(k)[-1], k.cargas_[0])
    _, s = seleccionar_canonico(X[:I], DOM, (1, 2), (1e-2, 1.0))
    cca.mapa_validacion(s.errores, elegido=(1, 1.0))
    c = FARCanonico(DOM, 2, 1e-2, [1, 2]).ajustar(X[:I])
    cca.correlaciones(c)
    cca.pesos(c)
    assert dibuja(cca.cargas(c), c.cargas_[1])
