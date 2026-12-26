"""Reajuste periódico durante la prueba: a mano, sin fuga y con bandas al día."""
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import exogenas_calendario
from model_times_series_fd.fit.bandas import limites_banda
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import FARCanonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.models.sarima_funcional import SARIMAFuncional
from model_times_series_fd.pipelines.etapas import evaluar_modelos
from model_times_series_fd.pipelines.pronostico import cortes_reajuste, pronostico_modelo
from model_times_series_fd.utils.quadrature import Dominio

G, T, I, H = 12, 160, 100, (1, 3)
DOM = Dominio(np.arange(1, G + 1) / G)
U = pd.date_range("2021-01-04", periods=T)
Z = exogenas_calendario(U, ("dia",))
OPC = dict(horizontes=H, w=None, calibracion="validacion", exogenas=Z,
           opciones_calibracion={"frac_val": 0.4, "pliegues": 2})
CONS = {"bosq": lambda: FARBosq(DOM, [1, 7], 2), "farx": lambda: FARBosq(DOM, 1, 2),
        "ko": lambda: FactoresPredictivos(DOM, 2, 1e-2, [1]), "cca": lambda: FARCanonico(DOM, 1, 1e-2, [1]),
        "sarima": lambda: SARIMAFuncional(DOM, (1, 0, 1), (0, 0, 0, 7), 2), "persistencia": lambda: Ingenuo(DOM)}


@pytest.fixture(scope="module")
def X():
    rng = np.random.default_rng(0)
    forma = np.column_stack([np.ones(G), np.sin(2 * np.pi * DOM.tau)])
    X = np.zeros((T, G))
    for i in range(1, T):
        X[i] = 0.6 * X[i - 1] + forma @ rng.normal(size=2) + 0.05 * rng.normal(size=G)
    return X + 2 * np.sin(2 * np.pi * U.dayofweek.to_numpy() / 7)[:, None]


def ajustar(nombre, X, n):
    return CONS[nombre]().ajustar(X[:n], **({"exogenas": Z[:n]} if nombre == "farx" else {}))


@pytest.fixture(scope="module")
def ev(X):
    return evaluar_modelos({k: ajustar(k, X, I) for k in CONS}, X, I, DOM, reajuste=20, **OPC)


@pytest.mark.parametrize("nombre", CONS)
def test_cada_dia_usa_el_ultimo_ajuste_anterior_a_su_origen(X, ev, nombre):
    cortes = cortes_reajuste(I, T, 20)
    assert cortes == [100, 120, 140]
    for h in H:
        p = ev["pronosticos"][(nombre, h, "puntual")][0]
        for j in (100, 119, 120, 121, 122, 141, 142, 159):
            c = max([k for k in cortes if k <= j - h + 1], default=I)     # el origen es j - h
            m = ajustar(nombre, X, c)
            esperado = pronostico_modelo(m, X, j, h, exogenas=Z)[0][0]
            # el SARIMA estima su arranque en el primer tramo que recibe: cambia en el orden de 1e-3
            assert np.allclose(p[j - I], esperado, atol=5e-3 if nombre == "sarima" else 1e-9)


def test_sin_fuga(X, ev):
    Y = X.copy()
    Y[125:] += 50
    otra = evaluar_modelos({k: ajustar(k, Y, I) for k in CONS}, Y, I, DOM, reajuste=20, **OPC)
    for (m, h, b), v in ev["pronosticos"].items():
        for a, c in zip(v, otra["pronosticos"][(m, h, b)]):
            assert np.array_equal(a[:125 - I], c[:125 - I])


def test_banda_con_los_errores_ya_vistos(X, ev):
    m = ajustar("bosq", X, I)
    E0 = m.errores_calibracion(H, "validacion", frac_val=0.4, pliegues=2)
    for h in H:
        p, li, ls = ev["pronosticos"][("bosq", h, "puntual")]
        E = X[I:] - p
        for j, visto in ((0, 0), (19, 0), (19 + h, 20), (45, 40)):
            errores = np.vstack([E0[h], E[:visto]])[-len(E0[h]):]
            lo, hi = limites_banda(errores, 0.95, "puntual", fuera_de_muestra=True)
            assert np.allclose(li[j] - p[j], lo) and np.allclose(ls[j] - p[j], hi)


def test_en_procesos_da_lo_mismo_y_sin_reajuste_no_cambia(X, ev):
    mods = {k: ajustar(k, X, I) for k in ("farx", "sarima")}
    par = evaluar_modelos(mods, X, I, DOM, reajuste=20, procesos=2, **OPC)
    for k, v in par["pronosticos"].items():
        assert all(np.allclose(a, b) for a, b in zip(v, ev["pronosticos"][k]))
    fijo = evaluar_modelos(mods, X, I, DOM, **OPC)
    largo = evaluar_modelos(mods, X, I, DOM, reajuste=T, **OPC)
    pd.testing.assert_frame_equal(fijo["tabla"], largo["tabla"])


def test_validaciones(X):
    m = {"b": ajustar("bosq", X, I)}
    with pytest.raises(ValueError, match="validacion"):
        evaluar_modelos(m, X, I, DOM, reajuste=20)
    with pytest.raises(ValueError):
        cortes_reajuste(I, T, 0)
