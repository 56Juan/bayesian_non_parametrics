"""Los gráficos dibujan lo que reciben: se revisan los datos de las líneas, no la estética."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.graphics import descriptivo, etapas, rodante
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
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


def test_nivel_y_perfil(X):
    ax = rodante.nivel_en_el_tiempo(X, DOM.tau, U, np.arange(T) < 3, ventana=7)
    assert dibuja(ax, X @ DOM.w)
    assert dibuja(rodante.perfil_intradia(X, DOM.tau), X.mean(axis=0))


def test_etapas_de_evaluacion(X, ev):
    etapas.curvas_y_nivel(X, DOM.tau, U, I)
    ax = etapas.error_por_K(comparar_bases(X[:I], DOM, (3, 5), bases=("fourier", "bspline")))
    assert all(float(k).is_integer() for k in ax.get_xticks())                 # K es entero
    etapas.nucleo(FARBosq(DOM, [1], 2).ajustar(X[:I]), ponderar=True)
    pred = ev["pronosticos"][("bosq", 1, "puntual")][0]
    ax = etapas.pronostico_en_secuencia(ev, "bosq", U, DOM.tau, dias=3, desde=2)
    assert dibuja(ax, X[I + 2:I + 5].ravel()) and dibuja(ax, pred[2:5].ravel())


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
    for c, parte in (("error_base", 0.25), ("error_modelo", 0.75), ("error_total", 1.0)):
        t[c] = t["relativo"] * np.sqrt(parte)
    nombres = {"FAR|splinet": "FAR de Bosq, rezago 1, 2 componentes, base splinets (K = 9)"}
    ax = etapas.error_base_y_modelo(t, orden, 1, limite=1.2, etiquetas=nombres)
    assert len(ax) == 2                                                 # una base por panel
    anchos = [b.get_width() for b in ax[0].patches]
    assert np.allclose(anchos, [0.25, 0.0625, 1.0, 0.75, 0.1875, 0.2])   # la última se corta en 1.2
    textos = [x.get_text() for x in ax[0].texts]
    assert {"sigue hasta 4.0000", "25.0000 %", "75.0000 %", "0.2500", "0.4330", "0.5000"} <= set(textos)
    assert [x.get_text() for x in ax[0].texts if x.get_fontweight() == "bold"] == ["base", "modelo", "total", "0.5000"]
    assert [e.get_text() for e in ax[0].get_yticklabels()][1] == "FAR de Bosq, rezago 1, 2 componentes"


def test_serie_de_metricas():
    fechas = pd.date_range("2024-01-30", periods=5)
    t = pd.DataFrame({"mae": np.arange(10.0), "picp": 0.9}, pd.MultiIndex.from_product(
        [("a", "b"), fechas], names=["modelo", "hasta"]))
    ax = etapas.serie_de_metricas(t, {"MAE": "mae", "cobertura": "picp"}, ["b"], nominal={"picp": 0.95})
    assert len(ax) == 2 and len(ax[0].lines) == 1 and len(ax[1].lines) == 2
    assert np.allclose(ax[0].lines[0].get_ydata(), np.arange(5.0, 10.0))
