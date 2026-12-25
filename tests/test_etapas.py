import json

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.fit.pruebas import diebold_mariano, ljung_box
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.pipelines.etapas import (comparar_bases, construir_base, guardar_modelos,
                                                    guardar_pronosticos,
                                                    estacionalidad_semanal, nivel_wavelet,
                                                    evaluar_modelos, guardar_configuracion,
                                                    ljung_box_residuos, pruebas_dm, representar,
                                                    resumen_por_horizonte, unir_evaluaciones)
from model_times_series_fd.utils.quadrature import Dominio

G = 24
DOM = Dominio(np.arange(1, G + 1) / G)


def far1(T=400, phi=0.6, semilla=0):
    """Curvas FAR(1) suaves: X_{t+1} = phi X_t + ruido con forma."""
    rng = np.random.default_rng(semilla)
    t = DOM.tau
    forma = np.column_stack([np.ones(G), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    X = np.zeros((T, G))
    for i in range(1, T):
        X[i] = phi * X[i - 1] + forma @ (rng.normal(size=3) * [1, 0.5, 0.3]) + 0.05 * rng.normal(size=G)
    return X + 2.0


def referencias(X):
    """Persistencia, ingenua semanal y un FAR(1), ajustados."""
    return {"persistencia": Ingenuo(DOM, 1).ajustar(X), "semanal": Ingenuo(DOM, 7).ajustar(X),
            "bosq": FARBosq(DOM, 1, 2).ajustar(X)}


# ---------------------------------------------------------------- bases

def test_comparar_bases_error_baja_con_K_y_salta_invalidos():
    X = far1(80)
    t = comparar_bases(X[:60], DOM, [3, 4, 5, 6, 8, 12], bases=("bspline", "fourier"),
                       X_eval=X[60:])
    assert set(t.base) == {"bspline", "fourier"}
    assert set(t[t.base == "fourier"].K) == {3, 5}                 # Fourier sólo impar
    assert set(t[t.base == "bspline"].K) == {4, 5, 6, 8, 12}       # B-spline cúbico: K >= 4
    for _, s in t.groupby("base"):
        assert np.all(np.diff(s.error_l2.to_numpy()) <= 1e-12)


def test_representar_elige_K_solo_con_entrenamiento():
    X = far1(120)
    Xs, info = representar(X, DOM, 80, "bspline")
    Y = X.copy()
    Y[80:] += np.random.default_rng(1).normal(scale=3, size=Y[80:].shape)
    Ys, info2 = representar(Y, DOM, 80, "bspline")
    assert info["K"] == info2["K"]
    assert np.allclose(Xs[:80], Ys[:80])
    assert representar(X, DOM, 80, None)[1]["K"] is None


def test_construir_base_nuevas_y_K_invalidos():
    assert construir_base("splinet", DOM, 8, metodo="bilateral", periodica=True).K == 8
    assert construir_base("tramos", DOM, 6).K == 6
    with pytest.raises(ValueError):
        construir_base("tramos", DOM, 5)                     # 5 no divide a G
    J = nivel_wavelet(G)
    assert G % 2**J == 0 and (J == 5 or G % 2 ** (J + 1))
    with pytest.raises(ValueError):
        construir_base("wavelet", DOM, 5, familia="d4")      # fuera de los cortes de nivel


def test_representar_bases_nuevas_con_opciones():
    X = far1(120)
    for base, op in [("splinet", {"metodo": "splinet"}), ("wavelet", {"familia": "haar"}),
                     ("tramos", {})]:
        Xs, info = representar(X, DOM, 80, base, opciones=op)
        assert Xs.shape == X.shape and info["opciones"] == op
        assert info["K"] in info["criterio"]
    t = comparar_bases(X[:80], DOM, range(1, G + 1), bases=("wavelet", "tramos"),
                       opciones={"wavelet": {"familia": "d4"}})
    assert set(t.base) == {"wavelet", "tramos"}


# ---------------------------------------------------------------- persistencia

def test_ingenuo():
    X = far1(50)
    p = Ingenuo(DOM, 1).ajustar(X).predecir(X, 3)
    assert np.allclose(p, X)                                  # origen k -> X_k
    s = Ingenuo(DOM, 7).ajustar(X)
    assert np.allclose(s.predecir(X, 2), X[1:50 - 5])          # X_{o+2-7}: estado j = 5
    assert np.allclose(s.predecir(X, 9), X[1:50 - 5])          # k = 14, j = 5
    assert np.isnan(s.radio_espectral()) and np.isnan(s.proporcion_explicada())
    with pytest.raises(NotImplementedError):
        s.nucleo()
    with pytest.raises(ValueError):
        Ingenuo(DOM, 0)


# ---------------------------------------------------------------- evaluación

def test_evaluar_modelos_alinea_y_suma_la_estacionalidad():
    X = far1(260)
    i_ini = 200
    ref = referencias(X[:i_ini])
    ko = FactoresPredictivos(DOM, 2, 1e-2).ajustar(X[:i_ini])
    ev = evaluar_modelos({"KO": ko, **ref}, X, i_ini, DOM, horizontes=(1, 3), w=20)
    p, li, ls = ev["pronosticos"][("persistencia", 3, "puntual")]
    assert np.allclose(p, X[i_ini - 3:-3]) and np.all(li <= p) and np.all(p <= ls)
    assert set(ev["perdidas"]) == {(k, h) for k in ("KO", *ref) for h in (1, 3)}
    n_filas = 4 * 2 * 2                                   # 4 modelos, x 2 h, x 2 bandas
    assert len(ev["tabla"]) == n_filas
    assert np.allclose(ev["perdidas"][("semanal", 1)],
                       (X[i_ini:] - X[i_ini - 7:-7]) ** 2 @ DOM.w)
    u = pd.date_range("2020-01-01", periods=len(X), freq="D")
    S = estacionalidad_semanal(X, u, i_ini)
    ev2 = evaluar_modelos({"persistencia_dsem": Ingenuo(DOM).ajustar((X - S)[:i_ini])}, X, i_ini, DOM,
                          w=None, estacional=S)
    esperado = S[i_ini:] + (X - S)[i_ini - 1:-1]
    assert np.allclose(ev2["pronosticos"][("persistencia_dsem", 1, "puntual")][0], esperado)
    juntas = unir_evaluaciones(ev, ev2)
    assert len(juntas["tabla"]) == n_filas + 2
    r = resumen_por_horizonte(juntas)
    assert np.allclose(r.loc[(1, "persistencia"), "rmse_f/persistencia"], 1.0)
    dm = pruebas_dm(juntas, "KO")
    assert set(dm.rival) == {"persistencia", "semanal", "bosq", "persistencia_dsem"}
    assert len(dm) == 4 + 3                               # h = 1: 4 rivales; h = 3: 3


def test_estacionalidad_semanal_solo_usa_entrenamiento():
    X = far1(100)
    u = pd.date_range("2021-03-01", periods=100, freq="D")
    Y = X.copy()
    Y[70:] += 5
    assert np.allclose(estacionalidad_semanal(X, u, 70), estacionalidad_semanal(Y, u, 70))


# ---------------------------------------------------------------- pruebas

def test_diebold_mariano():
    rng = np.random.default_rng(0)
    a, b = rng.chisquare(1, 500), rng.chisquare(1, 500)
    est, p = diebold_mariano(a, b, 1)
    d = a - b
    hln = d.mean() / np.sqrt(d.var() / d.size) * np.sqrt((d.size - 1) / d.size)
    assert np.isclose(est, hln) and p > 0.01
    est, p = diebold_mariano(0.5 * a, b, 3)
    assert est < 0 and p < 1e-6
    assert np.isnan(diebold_mariano(a, a, 1)[0])


def test_ljung_box_distingue_ruido_de_ar():
    rng = np.random.default_rng(1)
    e = rng.normal(size=600)
    x = np.zeros(600)
    for i in range(1, 600):
        x[i] = 0.5 * x[i - 1] + e[i]
    assert ljung_box(e, 10)[1] > 0.01 and ljung_box(x, 10)[1] < 1e-6
    t = ljung_box_residuos(np.outer(x, np.ones(G)), DOM, rezagos=(5,))
    assert t.set_index("serie").loc["nivel", "p_valor"] < 1e-6


def test_guardar_configuracion(tmp_path):
    cfg = {"HORIZONTES": (1, 7), "CORTE": pd.Timestamp("2014-01-01"), "K": np.int64(5),
           "KS": range(1, 4), "anidado": {"a": (1, 2)}}
    r = guardar_configuracion(cfg, tmp_path / "x" / "config.json")
    leido = json.loads(r.read_text(encoding="utf-8"))
    assert leido["HORIZONTES"] == [1, 7] and leido["K"] == 5 and leido["anidado"]["a"] == [1, 2]
    assert leido["CORTE"].startswith("2014-01-01")


def test_guardar_modelos_y_pronosticos(tmp_path):
    X = far1(60)
    mods = {"persistencia": Ingenuo(DOM, 1).ajustar(X[:40]), "semanal": Ingenuo(DOM, 7).ajustar(X[:40])}
    ev = evaluar_modelos(mods, X, 40, DOM, horizontes=(1, 2), w=None)
    import pickle
    r = guardar_modelos(mods, tmp_path / "m.pkl")
    assert set(pickle.loads(r.read_bytes())) == set(mods)
    cols = [f"t{g}" for g in range(G)]
    t = pd.read_csv(guardar_pronosticos(ev, pd.date_range("2020-01-01", periods=60), cols,
                                        tmp_path / "p.csv.gz", con_bandas=["semanal"]))
    pred = t[(t.valor == "pred") & (t.modelo == "persistencia") & (t.h == 1)]
    assert len(pred) == 20 and np.allclose(pred[cols].to_numpy(), X[39:59], rtol=1e-5)
    assert set(t[t.modelo == "persistencia"].valor) == {"pred"}
    assert {"li", "ls"} <= set(t[t.modelo == "semanal"].valor)


def test_graficos_nuevos_no_fallan():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from model_times_series_fd.graphics import etapas as graf
    X = far1(60)
    u = pd.date_range("2020-01-01", periods=60)
    b = construir_base("splinet", DOM, 8)
    Xs = b.suavizar(X)
    inc = np.zeros(60, bool)
    inc[50] = True
    graf.perfil_semanal(X, DOM.tau, u, 40)
    graf.funciones_base(b)
    graf.reconstruccion_dias(X, Xs, DOM.tau, u, 40, inc)
    graf.error_por_tau({"ent": X[:40] - Xs[:40], "prueba": X[40:] - Xs[40:]}, DOM.tau)
    graf.coeficientes_en_tiempo(b.coeficientes(X), u, 40)
    graf.residuos_por_tau(X[1:] - X[:-1], DOM.tau)
    plt.close("all")


def test_evaluar_contra_lo_observado_y_un_solo_denominador():
    X = far1(260)
    i_ini = 200
    O = X + 0.1 * np.random.default_rng(1).normal(size=X.shape)        # observado sin representar
    u = pd.date_range("2020-01-01", periods=len(X), freq="D")
    S = estacionalidad_semanal(X, u, i_ini)
    ref = referencias(X[:i_ini])
    rd = {k + "_dsem": v for k, v in referencias((X - S)[:i_ini]).items() if k != "semanal"}
    ev = unir_evaluaciones(
        evaluar_modelos(ref, X, i_ini, DOM, w=None, observado=O),
        evaluar_modelos(rd, X, i_ini, DOM, w=None, estacional=S, observado=O))
    pred = ev["pronosticos"][("bosq_dsem", 1, "puntual")][0]
    assert np.allclose(ev["perdidas_observado"][("bosq_dsem", 1)], (O[i_ini:] - pred) ** 2 @ DOM.w)
    t, to = (e.set_index(["modelo", "banda"]).rmse_f for e in (ev["tabla"], ev["tabla_observado"]))
    assert not np.isclose(t[("bosq", "puntual")], to[("bosq", "puntual")])
    r = resumen_por_horizonte(ev)
    assert np.isclose(r.loc[(1, "persistencia"), "rmse_f/persistencia"], 1.0)
    assert np.isclose(r.loc[(1, "bosq_dsem"), "rmse_f/persistencia"],
                      t[("bosq_dsem", "puntual")] / t[("persistencia", "puntual")])
    assert np.isclose(r.loc[(1, "bosq"), "rmse_f/persistencia"],
                      t[("bosq", "puntual")] / t[("persistencia", "puntual")])
    ro = resumen_por_horizonte(ev, tabla="tabla_observado")
    assert np.isclose(ro.loc[(1, "bosq"), "rmse_f"], to[("bosq", "puntual")])
    with pytest.raises(ValueError):
        unir_evaluaciones(evaluar_modelos(ref, X, i_ini, DOM, w=None),
                          evaluar_modelos(rd, X, i_ini, DOM, w=None, estacional=S, observado=O))


def test_correccion_semanal_por_pliegue_sin_fuga():
    import pickle

    from model_times_series_fd.fit.metricas import rmse_f
    from model_times_series_fd.models.far.comun import bloques_de_validacion
    from model_times_series_fd.models.far.far_bosq import FARBosq
    from model_times_series_fd.pipelines.etapas import CorreccionSemanal

    u = pd.date_range("2020-01-01", periods=260, freq="D")
    X = far1(260) + 3 * np.sin(2 * np.pi * u.dayofweek.to_numpy() / 7)[:, None]
    i_ini = 200
    S = estacionalidad_semanal(X, u, i_ini)
    P = CorreccionSemanal(X, u, i_ini)
    bloques = bloques_de_validacion(i_ini, 0.2, 3)
    for a, _ in bloques:                                   # Z + P(a) = X - S_a, sin filas >= a
        assert np.allclose((X - S) + P(a), X - estacionalidad_semanal(X, u, a))
        Xp = X.copy()
        Xp[a:] += 100.0
        Pp = CorreccionSemanal(Xp, u, i_ini)
        Sp = estacionalidad_semanal(Xp, u, i_ini)
        assert np.allclose(((Xp - Sp) + Pp(a))[:a], ((X - S) + P(a))[:a])
    Z = (X - S)[:i_ini]
    m = FARBosq(DOM, 1, 2, pliegues=3, pliegue=P).ajustar(Z)
    obs, pred = [], []
    for a, b in bloques:                                   # la cuenta a mano, S re-estimada
        Za = X[:i_ini] - estacionalidad_semanal(X, u, a)[:i_ini]
        f = FARBosq(DOM, 1, 2).ajustar(Za[:a])
        pred.append(f.predecir(Za[a - 1:b - 1]))
        obs.append(Za[a:b])
    assert np.isclose(m.seleccion_.rmse_val, rmse_f(np.vstack(obs), np.vstack(pred), DOM))
    assert not np.isclose(m.seleccion_.rmse_val, FARBosq(DOM, 1, 2, pliegues=3).ajustar(Z)
                          .seleccion_.rmse_val)
    pv = FARBosq(DOM, 1, "prediccion", pliegues=3, pliegue=P).ajustar(Z)
    assert pv.seleccion_.validacion["pliegues"] == 3
    pickle.loads(pickle.dumps(pv))
    con, sin = (seleccionar_factores(Z, DOM, (1, 2), (1e-2,), pliegues=3, pliegue=p)[1].errores
                for p in (P, None))
    assert not np.allclose(list(con.values()), list(sin.values()))


def test_validacion_con_varios_h_promedia_los_rmse():
    from model_times_series_fd.models.far.comun import validar_por_prediccion
    from model_times_series_fd.models.far.far_bosq import FARBosq

    X = far1(200)
    cons = lambda d: FARBosq(DOM, 1, d)
    _, e = {}, {}
    for h in (1, 2, 3):
        e[h] = validar_por_prediccion(X, DOM, cons, [2, 4], h, 0.2, 2)[1]
    _, e123 = validar_por_prediccion(X, DOM, cons, [2, 4], (3, 1, 2), 0.2, 2)
    for d in (2, 4):
        assert np.isclose(e123[d], np.mean([e[h][d] for h in (1, 2, 3)]))
    m = FARBosq(DOM, 1, "prediccion", max_componentes=4, h_val=(1, 2), pliegues=2).ajustar(X)
    assert m.seleccion_.validacion["h_val"] == (1, 2)
    with pytest.raises(ValueError):
        FARBosq(DOM, 1, h_val=(0, 1))


def test_elegir_principales_por_parsimonia_dentro_del_margen():
    from model_times_series_fd.pipelines.etapas import elegir_principales

    s = pd.DataFrame({"modelo": ["A1", "A17", "B1", "B2"], "familia": ["a", "a", "b", "b"],
                      "rezagos": ["[1]", "[1, 7]", [1], [1]], "d": [5, 3, 8, 2],
                      "rmse_val": [1.004, 1.000, 2.0, 2.009]})
    assert elegir_principales(s) == ({"a": "A17", "b": "B1"}, "A17")
    assert elegir_principales(s, 0.005) == ({"a": "A1", "b": "B2"}, "A1")


def test_filtrar_dias_recalcula_sobre_los_conservados():
    from model_times_series_fd.fit.metricas import rmse_f
    from model_times_series_fd.pipelines.etapas import filtrar_dias

    X = far1(260)
    ev = evaluar_modelos(referencias(X[:200]), X, 200, DOM, w=None, observado=X + 0.1)
    c = np.arange(60) % 5 != 0
    f = filtrar_dias(ev, c, DOM)
    pred = ev["pronosticos"][("bosq", 1, "puntual")][0]
    t = f["tabla"].set_index(["modelo", "h", "banda"])
    assert np.isclose(t.loc[("bosq", 1, "puntual"), "rmse_f"], rmse_f(X[200:][c], pred[c], DOM))
    assert np.isclose(np.sqrt(f["perdidas"][("bosq", 1)].mean()), rmse_f(X[200:][c], pred[c], DOM))
    assert f["tabla_observado"].shape == ev["tabla_observado"].shape
    with pytest.raises(ValueError):
        filtrar_dias(ev, c[:-1], DOM)


def test_feriados_chile():
    from model_times_series_fd.analisis import feriados_chile

    f = set(feriados_chile([2024, 2025]).strftime("%Y-%m-%d"))
    assert {"2024-01-01", "2024-03-29", "2025-04-18", "2025-09-18", "2025-12-25"} <= f
    assert "2023-06-26" in set(feriados_chile([2023]).strftime("%Y-%m-%d"))    # 29-jun jueves → lunes 26
    assert "2023-10-09" in set(feriados_chile([2023]).strftime("%Y-%m-%d"))
