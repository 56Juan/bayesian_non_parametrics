"""Los gráficos dibujan lo que reciben: se revisan los datos de las líneas, no la estética."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.graphics import (bosq, cca, descriptivo, etapas, fgarch, ko, rodante)
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import FARCanonico, seleccionar_canonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.models.garch_funcional import EWMAFuncional, FGARCH11, VarianzaConstante
from model_times_series_fd.models.gemelas import Ingenuo, T1Nivel
from model_times_series_fd.pipelines.etapas import comparar_bases, evaluar_modelos
from model_times_series_fd.pipelines.fgarch import evaluar_varianza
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
    mods = {"bosq": FARBosq(DOM, [1], 2), "T1": T1Nivel(DOM), "persistencia": Ingenuo(DOM)}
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
    etapas.error_por_K(comparar_bases(X[:I], DOM, (3, 5), bases=("fourier", "bspline")))
    etapas.nucleo(FARBosq(DOM, [1], 2).ajustar(X[:I]), ponderar=True)
    etapas.metricas_por_horizonte(ev)
    pred = ev["pronosticos"][("bosq", 1, "puntual")][0]
    ax = etapas.pronostico_en_secuencia(ev, "bosq", U, DOM.tau, dias=3, desde=2)
    assert dibuja(ax, X[I + 2:I + 5].ravel()) and dibuja(ax, pred[2:5].ravel())
    v = ev["ventanas"]
    v = v[(v.modelo == "bosq") & (v.h == 1) & (v.banda == "puntual")]
    assert dibuja(etapas.metrica_en_ventanas(ev, ["bosq"], U), v["rmse_f"])
    P = ev["perdidas"]
    assert dibuja(etapas.perdida_acumulada(ev, "bosq", ["T1"], U), np.cumsum(P[("bosq", 1)] - P[("T1", 1)]))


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


def test_fgarch():
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(T, G))
    f = FGARCH11.con_bsplines(DOM, 3).ajustar(Y[:I])
    mods = {"FGARCH": f, "constante": VarianzaConstante(DOM).ajustar(Y[:I]),
            "ewma": EWMAFuncional(DOM).ajustar(Y[:I])}
    e = evaluar_varianza(mods, Y, I, np.zeros((T - I, G)), Y[I:], DOM, w=None)
    fechas, S2 = U[I:], e["varianzas"]
    fgarch.sigma_en_tiempo(S2["FGARCH"], fechas, DOM.tau, corte=fechas[5])
    ax = fgarch.volatilidad_integrada(Y[I:], S2, fechas, DOM.tau)
    assert dibuja(ax, Y[I:] ** 2 @ DOM.w) and dibuja(ax, S2["ewma"] @ DOM.w)
    assert dibuja(fgarch.perfil_sigma(S2, DOM.tau, Y[I:]), np.sqrt(S2["constante"]).mean(axis=0))
    assert dibuja(fgarch.nucleos_fgarch(f, DOM.tau)[0], f.omega())
    P = e["perdidas"]
    assert dibuja(fgarch.qlike_acumulado(e, "FGARCH", ["ewma"], fechas),
                  np.cumsum(P[("FGARCH", 1)] - P[("ewma", 1)]))
    ax = fgarch.bandas_en_secuencia(e, ["FGARCH"], fechas, G, dias=2)
    assert dibuja(ax, e["pronosticos"][("FGARCH", 1, "puntual")][1][:2].ravel())
    fgarch.lyapunov(pd.DataFrame({"modelo": ["FGARCH", "ewma"], "persistencia": [0.9, np.nan],
                                  "lyapunov_hs": [0.1, np.nan], "lyapunov_producto": [-0.1, np.nan]}))
    t = pd.DataFrame({"base": ["constante", "ewma", "bspline", "bspline"], "M": [np.nan, np.nan, 3, 4],
                      "estimador": ["", "", "mco", "mco"], "qlike_val": [1.0, 1.2, 0.9, np.inf]})
    assert dibuja(fgarch.validacion_qlike(t), [0.9, np.nan])
