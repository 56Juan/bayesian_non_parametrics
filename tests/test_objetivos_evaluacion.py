"""Evaluar contra la serie observada, comparar entre bases y volver a la escala original."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import exogenas_calendario
from model_times_series_fd.fit.metricas import evaluar, picp, picp_simultaneo, rmse_f
from model_times_series_fd.fit.pruebas import diebold_mariano
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.models.sarima_funcional import SARIMAFuncional
from model_times_series_fd.pipelines.etapas import (describir_modelo, evaluar_modelos,
                                                    mejores_por_validacion, metricas_en_ventanas,
                                                    pruebas_dm, representar, separar_errores,
                                                    tabla_metricas, unir_bases)
from model_times_series_fd.utils.quadrature import Dominio

G, T, I = 24, 160, 110
DOM = Dominio(np.arange(1, G + 1) / G)


@pytest.fixture(scope="module")
def evs():
    rng = np.random.default_rng(3)
    Y = np.zeros((T, G))
    for t in range(1, T):
        Y[t] = 0.6 * Y[t - 1] + rng.normal() + np.sin(2 * np.pi * DOM.tau) * rng.normal() + 0.3 * rng.normal(size=G)
    Y = 0.2 * Y + 2
    out = {}
    for base, K in (("bspline", 8), ("fourier", 5)):
        X = representar(Y, DOM, I, base, K=K)[0]
        mods = {"bosq": FARBosq(DOM, [1], 2), "ko": FactoresPredictivos(DOM, 2, 1e-2, [1]),
                "persistencia": Ingenuo(DOM)}
        out[base] = evaluar_modelos({k: m.ajustar(X[:I]) for k, m in mods.items()}, X, I, DOM,
                                    (1, 2), 0.9, 20, observado=Y)
    return Y, out


def test_dm_y_tabla_contra_lo_observado(evs):
    Y, e = evs
    ev = e["bspline"]
    p = {m: ev["pronosticos"][(m, 1, "puntual")][0] for m in ("bosq", "ko")}
    for obs, objetivo in ((False, ev["obs"]), (True, Y[I:])):
        L = {m: (objetivo - p[m]) ** 2 @ DOM.w for m in p}
        d = pruebas_dm(ev, "bosq", ["ko"], observado=obs).set_index("h").loc[1]
        assert np.allclose((d["dm"], d["p_valor"]), diebold_mariano(L["bosq"], L["ko"], 1))
        t = ev["tabla_observado" if obs else "tabla"].set_index(["modelo", "h", "banda"])
        assert np.isclose(t.loc[("bosq", 1, "puntual"), "rmse_f"], rmse_f(objetivo, p["bosq"], DOM))


def test_sin_observado_avisa(evs):
    sin = {k: v for k, v in evs[1]["bspline"].items() if "observado" not in k}
    for f in (lambda: pruebas_dm(sin, "bosq", observado=True),
              lambda: separar_errores(sin, DOM), lambda: unir_bases({"a": sin}, DOM)):
        with pytest.raises(ValueError, match="observada"):
            f()


def test_unir_bases_compara_contra_la_misma_serie(evs):
    Y, e = evs
    ev = unir_bases(e, DOM, 0.9, w=20)
    assert np.array_equal(ev["obs"], Y[I:]) and ev["i_ini"] == I and ev["ventanas"] is not None
    t = ev["tabla"].set_index(["modelo", "h", "banda"])
    for base in e:
        o = e[base]["tabla_observado"].set_index(["modelo", "h", "banda"])
        assert np.allclose(t.loc[(f"bosq|{base}", 1, "puntual")], o.loc[("bosq", 1, "puntual")])
    d = pruebas_dm(ev, "bosq|bspline", ["bosq|fourier"])
    L = [((Y[I:] - e[b]["pronosticos"][("bosq", 2, "puntual")][0]) ** 2) @ DOM.w for b in ("bspline", "fourier")]
    assert np.isclose(d.set_index("h").loc[2, "dm"], diebold_mariano(*L, 2)[0])
    otra = {**e["fourier"], "obs_observado": e["fourier"]["obs_observado"] + 1}
    with pytest.raises(ValueError, match="comparten"):
        unir_bases({"a": e["bspline"], "b": otra}, DOM)


def test_tabla_metricas_separa_base_y_modelo(evs):
    Y, e = evs
    t = tabla_metricas(e, DOM, nivel=0.9)
    f = t.loc[(2, "bosq", "fourier")]
    p, li, ls = e["fourier"]["pronosticos"][("bosq", 2, "puntual")]
    ref = e["bspline"]["pronosticos"][("persistencia", 2, "puntual")][0]
    assert len(t) == 2 * 3 * 2
    assert np.allclose(t["error_total"] ** 2, t["error_base"] ** 2 + t["error_modelo"] ** 2)
    assert np.isclose(f["relativo"], rmse_f(Y[I:], p, DOM) / rmse_f(Y[I:], ref, DOM))
    assert np.isclose(f["picp"], picp(e["fourier"]["obs"], li, ls))
    assert np.isclose(f["picp_observado"], picp(Y[I:], li, ls))
    o = evaluar(Y[I:], p, DOM, li, ls, 0.9)
    for m in ("linf_medio", "linf_max", "mpiw", "winkler", "winkler_max_medio", "winkler_max_glob"):
        assert np.isclose(f[m], o[m]), m
    _, li, ls = e["fourier"]["pronosticos"][("bosq", 2, "simultaneo")]
    assert np.isclose(f["picp_simultaneo"], picp_simultaneo(e["fourier"]["obs"], li, ls))


def test_metricas_en_ventanas(evs):
    Y, e = evs
    n, U, nombre = T - I, pd.date_range("2024-01-01", periods=T), "bosq|fourier"
    v = metricas_en_ventanas(e, [nombre, "persistencia|bspline"], U, DOM, w=30, h=2, nivel=0.9)
    f = v.loc[nombre]
    assert len(f) == n - 30 + 1 and len(v) == 2 * len(f)                # días 1 a 30, 2 a 31, ...
    assert list(f["desde"][:2]) == [U[I], U[I + 1]] and list(f.index[:2]) == [U[I + 29], U[I + 30]]
    assert f.index[-1] == U[-1]
    p, li, ls = e["fourier"]["pronosticos"][("bosq", 2, "puntual")]
    assert np.isclose(f["error_total"].iloc[1], rmse_f(Y[I + 1:I + 31], p[1:31], DOM))
    assert np.isclose(f["picp"].iloc[1], picp(e["fourier"]["obs"][1:31], li[1:31], ls[1:31]))
    toda = metricas_en_ventanas(e, [nombre], U, DOM, w=n, h=2, nivel=0.9).iloc[0].drop("desde")
    t = tabla_metricas(e, DOM, nivel=0.9).loc[(2, "bosq", "fourier")]
    assert np.allclose(toda.astype(float), t[toda.index])               # toda la prueba: el valor de la tabla
    with pytest.raises(ValueError):
        metricas_en_ventanas(e, [nombre], U, DOM, w=n + 1)


def test_describir_modelo():
    X = np.random.default_rng(0).normal(size=(T, G)).cumsum(1)
    Z = exogenas_calendario(pd.date_range("2024-01-01", periods=T), ("dia",))
    d = lambda m, *a, **k: describir_modelo(m.ajustar(X, **k), *a)
    assert d(FARBosq(DOM, [1, 2, 3], 2), "fourier", 5, exogenas=Z) == (
        "FARX de Bosq, rezagos 1 a 3, con día de la semana, 2 componentes, base Fourier (K = 5)")
    assert d(FactoresPredictivos(DOM, 1, 1e-2, [1])) == "FAR KO (Kargin-Onatski), rezago 1, 1 componente"
    assert d(FARBosq(DOM, [1, 7], 2)).startswith("FAR de Bosq, rezagos 1, 7,")
    assert d(SARIMAFuncional(DOM, (1, 0, 0), (1, 0, 0, 7), 2)) == (
        "SARIMA funcional (1, 0, 0)(1, 0, 0)[7], operadores completos, 2 componentes")
    assert d(Ingenuo(DOM), "tramos", 4) == "Persistencia, repite el día anterior, base tramos (K = 4)"


def test_mejores_por_validacion_suma_el_error_de_la_base():
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(T, G)).cumsum(1)
    rep = {"a": Y + 0.5, "b": Y.copy()}
    val = {"frac_val": 0.2, "pliegues": 1, "h_val": 1}
    m = lambda e, v=val: SimpleNamespace(seleccion_=SimpleNamespace(rmse_val=e, validacion=v))
    ms = {"a": {"x": m(1.0), "y": m(3.0)}, "b": {"x": m(1.05), "y": m(2.0)}}
    r = mejores_por_validacion(ms, rep, Y, I, DOM, {"g": ("x", "no está"), "k": ("y",)})
    assert list(r["nombre"]) == ["x|b", "y|b"]             # x|a gana sólo si se ignora la base
    assert np.allclose(r["val_total"], [1.05, 2.0])
    ms["a"]["x"] = m(1.0, {**val, "h_val": 3})
    with pytest.raises(ValueError, match="misma validación"):
        mejores_por_validacion(ms, rep, Y, I, DOM, {"g": ("x",)})


def test_separar_errores(evs):
    Y, e = evs
    ev = e["fourier"]
    s = separar_errores(ev, DOM, nivel=0.9)
    p = ev["pronosticos"][("bosq", 2, "puntual")][0]
    f = s.loc[(2, "bosq", "rmse_f")]
    b, m, t = rmse_f(Y[I:], ev["obs"], DOM), rmse_f(ev["obs"], p, DOM), rmse_f(Y[I:], p, DOM)
    assert np.allclose(f[["base", "modelo", "total", "delta"]].astype(float), (b, m, t, t - m))
    assert np.allclose(f[["prop_base", "prop_modelo"]].astype(float), (b**2 / t**2, m**2 / t**2))
    assert np.isnan(s.loc[(2, "bosq", "mae_f"), "prop_base"])
    with pytest.raises(ValueError):
        separar_errores(ev, DOM, banda="otra")
