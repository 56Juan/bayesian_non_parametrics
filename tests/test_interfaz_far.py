"""Interfaz común de los tres FAR (Bosq, KO, CCA): `Seleccion`, atributos, `resumen()`,
`tabla_validacion()` y `repr`."""

import re

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.models.far.comun import (ModeloFAR, Seleccion, seleccionar_por_validacion,
                                                    validar_por_prediccion)
from model_times_series_fd.models.far.far_bosq import FARBosq, ajustar_bosq
from model_times_series_fd.models.far.far_cca import FARCanonico, seleccionar_canonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.utils.quadrature import Dominio

TAU = np.linspace(0, 1, 30)
DOM = Dominio(TAU)
COMUNES = ("metodo", "rezagos", "estimador", "criterio", "d", "rmse_val", "proporcion_explicada",
           "radio_espectral", "n_obs", "n_ecuaciones")


def simular(T=400, seed=0):
    rng = np.random.default_rng(seed)
    base = np.array([np.sqrt(2) * np.cos(np.pi * (j + 1) * TAU) for j in range(4)])
    xi = np.zeros((T, 4))
    for t in range(2, T):
        xi[t] = 0.5 * xi[t - 1] + 0.2 * xi[t - 2] + rng.standard_normal(4) * [1, .7, .5, .3]
    return 1.0 + xi @ base + 0.05 * rng.standard_normal((T, TAU.size))


@pytest.fixture(scope="module")
def X():
    return simular()


MODELOS = {
    "bosq": lambda r: FARBosq(DOM, r, 3),
    "ko": lambda r: FactoresPredictivos(DOM, 3, 1e-2, r),
    "cca": lambda r: FARCanonico(DOM, 3, 1e-2, r),
}


def test_seleccion():
    s = Seleccion("prediccion", 2, {1: 0.5, 2: 0.3}, 0.3, [1, 2, 3],
                  {"frac_val": 0.2, "pliegues": 1, "h_val": 1})
    assert s.tabla().equals(pd.DataFrame({"d": [1, 2], "rmse_val": [0.5, 0.3]}))
    t = Seleccion.de_validacion("prediccion", (2, 0.1), {(1, 0.1): 0.4, (2, 0.1): 0.2},
                                [(1, 0.1), (2, 0.1)], {}, ("k", "alpha")).tabla()
    assert list(t.columns) == ["k", "alpha", "rmse_val"] and t.k.tolist() == [1, 2]
    with pytest.raises(ValueError):
        Seleccion("otro", 1, {}, np.nan, [], {})


@pytest.mark.parametrize("rezagos", [[1], [1, 2]])
@pytest.mark.parametrize("nombre", list(MODELOS))
def test_los_tres_exponen_la_interfaz_comun(X, nombre, rezagos):
    ent = X[:300]
    m = MODELOS[nombre](rezagos).ajustar(ent)
    assert isinstance(m, ModeloFAR) and m.metodo == nombre
    T, nrez = ent.shape[0], len(rezagos)
    assert m.rezagos_ == rezagos and m.d_ == 3 and np.array_equal(m.X_ent_, ent)
    assert np.allclose(m.mu_, ent.mean(axis=0))
    assert m.n_obs_ == (T, T - max(rezagos))
    assert np.all(np.diff(m.importancia_) <= 1e-12) and m.importancia_.size >= m.d_
    assert m.proporcion_explicada() == pytest.approx(m.importancia_[:3].sum() / m.importancia_.sum())
    assert m.pesos_.shape[1] == TAU.size * nrez and m.cargas_.shape[1] == TAU.size
    assert np.allclose(np.sum(m.direcciones_**2 * m.w, axis=1), 1.0)
    dim = 3 if nombre == "bosq" else TAU.size
    assert m.sigma_.shape == (dim, dim) and np.allclose(m.sigma_, m.sigma_.T)
    assert m.nucleo(rezagos[-1]).shape == (TAU.size, TAU.size)

    s = m.seleccion_                                   # "fijo": la misma validación, un candidato
    assert isinstance(s, Seleccion) and s.criterio == "fijo" and len(s.errores) == 1
    assert s.validacion == {"frac_val": 0.2, "pliegues": 1, "h_val": 1}
    _, e = validar_por_prediccion(ent, DOM, lambda _: MODELOS[nombre](rezagos), [0])
    assert s.rmse_val == pytest.approx(e[0], rel=1e-12)
    t = m.tabla_validacion()
    assert list(t.columns) == [*s.parametros, "rmse_val"] and len(t) == 1

    r = m.resumen()
    assert isinstance(r, pd.Series) and tuple(r.index[:len(COMUNES)]) == COMUNES
    assert r["metodo"] == nombre and r["d"] == 3 and r["n_obs"] == T and r["criterio"] == "fijo"
    assert r["radio_espectral"] == m.radio_espectral() and r["rmse_val"] == s.rmse_val
    propios = {"bosq": {"condicion"}, "ko": {"k", "alpha", "escala_alpha"},
               "cca": {"k", "suavidad", "escala_suavidad"}}[nombre]
    assert set(r.index) - set(COMUNES) == propios
    assert re.fullmatch(rf"\w+\(rezagos={re.escape(str(rezagos))}, d=3 por fijo, ρ=\d\.\d\d\)", repr(m))


def test_repr_sin_ajustar():
    assert repr(FARBosq(DOM, [1, 7])) == "FARBosq(rezagos=[1, 7], sin ajustar)"
    with pytest.raises(RuntimeError):
        FARBosq(DOM).resumen()


def test_bosq_propios(X):
    ent = X[:300]
    m = FARBosq(DOM, [1, 2], 3).ajustar(ent)
    assert m.autovalores_ is m.importancia_ and m.autofunciones_.shape == (3, TAU.size)
    assert m.scores_.shape == (300, 3) and set(m.A_) == {1, 2} and m.estimador_ == "mco"
    assert m.condicion_ == pytest.approx(m.autovalores_[0] / m.autovalores_[2])
    assert m.error_reconstruccion_ == pytest.approx(m.error_reconstruccion(ent))
    E = m.scores_[2:] - m.predecir_scores(ent)[:-1]
    assert np.allclose(m.sigma_, E.T @ E / E.shape[0])
    assert m.resumen()["estimador"] == "mco"
    assert FARBosq(DOM, 1, 3).ajustar(ent).resumen()["estimador"] == "yule_walker"


def test_bosq_varianza_evalua_la_regla(X):
    """Con "varianza", rmse_val es el de la regla rehecha en cada bloque de validación."""
    ent = X[:300]
    m = ajustar_bosq(ent, DOM, 1, 0.9, pliegues=2)
    _, e = validar_por_prediccion(ent, DOM, lambda _: FARBosq(DOM, 1, 0.9), [0.9], pliegues=2)
    s = m.seleccion_
    assert s.criterio == "varianza" and s.errores == {m.d_: e[0.9]} and s.rmse_val == e[0.9]
    assert m.resumen()["criterio"] == "varianza" and "por varianza" in repr(m)


def test_bosq_prediccion_tabla_validacion(X):
    m = ajustar_bosq(X[:300], DOM, [1, 2], "prediccion", max_componentes=5)
    t = m.tabla_validacion()
    assert t.d.tolist() == [1, 2, 3, 4, 5] and m.seleccion_.candidatos == [1, 2, 3, 4, 5]
    assert t.rmse_val.min() == pytest.approx(m.seleccion_.rmse_val)
    assert m.resumen()["rmse_val"] == m.seleccion_.errores[m.d_]


def test_ko_y_cca_con_la_seleccion_del_selector(X):
    ent = X[:300]
    el, sel = seleccionar_factores(ent, DOM, ks=(1, 2, 3), alphas=(1e-3, 1e-1))
    ko = FactoresPredictivos(DOM, **el).ajustar(ent, sel)
    assert ko.seleccion_ is sel and ko.resumen()["criterio"] == "prediccion"
    assert ko.tabla_validacion().shape == (6, 3) and "por prediccion" in repr(ko)
    el, sel = seleccionar_canonico(ent, DOM, ks=(1, 2), suavidades=(1e-2, 1.0))
    cca = FARCanonico(DOM, **el).ajustar(ent, sel)
    assert cca.resumen()["suavidad"] == el["suavidad"] and cca.seleccion_.parametros == ("k", "suavidad")


def test_seleccionar_por_validacion_sin_candidatos_ajustables(X):
    _, s = seleccionar_por_validacion(X[:20], DOM, lambda _: FARBosq(DOM, 1, 25), [25], "fijo")
    assert s.errores == {} and np.isnan(s.rmse_val)
    with pytest.raises(ValueError):
        seleccionar_por_validacion(X[:20], DOM, lambda _: FARBosq(DOM, 1, 25), [25])
