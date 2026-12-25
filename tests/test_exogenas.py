"""Variables exógenas en los FAR: regresión con errores FAR, igual en los tres métodos."""

import pickle

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import exogenas_calendario
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import FARCanonico, seleccionar_canonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.models.persistencia import Ingenuo
from model_times_series_fd.pipelines.etapas import evaluar_modelos, media_semanal
from model_times_series_fd.utils.quadrature import Dominio

G, T, N = 24, 700, 560
DOM = Dominio(np.arange(1, G + 1) / G)
FECHAS = pd.date_range("2022-01-01", periods=T)
MODELOS = {
    "bosq": lambda r: FARBosq(DOM, r, 3),
    "ko": lambda r: FactoresPredictivos(DOM, 3, 1e-2, r),
    "cca": lambda r: FARCanonico(DOM, 3, 1e-2, r),
}


@pytest.fixture(scope="module")
def datos():
    """FAR(1) más una curva propia el domingo y otra los días de una marca aleatoria."""
    rng = np.random.default_rng(3)
    t = DOM.tau
    forma = np.stack([np.ones(G), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    U = np.zeros((T, G))
    for i in range(1, T):
        U[i] = 0.6 * U[i - 1] + (rng.normal(size=3) * [1, 0.5, 0.3]) @ forma
    Z = exogenas_calendario(FECHAS)[["domingo"]].assign(marca=(rng.random(T) < 0.1).astype(float))
    beta = np.stack([-4 * np.sin(np.pi * t), 3 * t])
    return 5 + U + Z.to_numpy() @ beta, Z, beta


@pytest.mark.parametrize("rezagos", [[1], [1, 7]])
@pytest.mark.parametrize("nombre", list(MODELOS))
def test_recupera_el_efecto_y_mejora_el_pronostico(datos, nombre, rezagos):
    X, Z, beta = datos
    con = MODELOS[nombre](rezagos).ajustar(X[:N], exogenas=Z[:N])
    sin = MODELOS[nombre](rezagos).ajustar(X[:N])
    assert con.nombres_exogenas_ == ["domingo", "marca"]
    assert np.abs(con.coef_exogenas_ - beta).max() < 0.8
    e_con, e_sin = con.residuos(X[N:], exogenas=Z[N:]), sin.residuos(X[N:])
    # la innovación tiene varianza 1 + 0.25 / 2 + 0.09 / 2 = 1.17
    assert np.mean(e_con**2) < 1.17 * 1.15 and np.mean(e_con**2) < 0.75 * np.mean(e_sin**2)


@pytest.mark.parametrize("nombre", list(MODELOS))
def test_equivale_a_ajustar_sin_el_efecto(datos, nombre):
    X, Z, _ = datos
    m = MODELOS[nombre]([1, 7]).ajustar(X[:N], exogenas=Z[:N])
    ef = m.efecto_exogenas(Z)
    r = MODELOS[nombre]([1, 7]).ajustar(X[:N] - ef[:N])
    for h in (1, 3):
        ini = N - 10
        esperado = r.predecir(X[ini:N] - ef[ini:N], h) + ef[ini + 6 + h:N + h]
        assert np.allclose(m.predecir(X[ini:N], h, exogenas=Z[ini:N + h]), esperado)


def test_dia_de_la_semana_equivale_a_restar_la_media_semanal(datos):
    X, _, _ = datos
    Z, d = exogenas_calendario(FECHAS), FECHAS.dayofweek.to_numpy()
    S = media_semanal(X[:N], d[:N])[d]
    m = FARBosq(DOM, [1, 7], 3).ajustar(X[:N], exogenas=Z[:N])
    r = FARBosq(DOM, [1, 7], 3).ajustar((X - S)[:N])
    ini = N - 7
    assert np.allclose(m.predecir(X[ini:-1], exogenas=Z[ini:]), r.predecir((X - S)[ini:-1]) + S[N:])


@pytest.mark.parametrize("nombre", list(MODELOS))
def test_el_pronostico_no_usa_curvas_futuras(datos, nombre):
    X, Z, _ = datos
    m = MODELOS[nombre]([1, 7]).ajustar(X[:N], exogenas=Z[:N])
    Y = X.copy()
    Y[N + 20:] += 100
    a = m.predecir(X[N:-2], 2, exogenas=Z[N:])
    b = m.predecir(Y[N:-2], 2, exogenas=Z[N:])
    assert np.array_equal(a[:14], b[:14]) and not np.allclose(a[14], b[14])


def test_validacion_bandas_y_evaluacion_con_exogenas(datos):
    X, Z, _ = datos
    m = FARBosq(DOM, [1, 7], "prediccion", max_componentes=4).ajustar(X[:N], exogenas=Z[:N])
    sin = FARBosq(DOM, [1, 7], "prediccion", max_componentes=4).ajustar(X[:N])
    assert m.seleccion_.rmse_val < sin.seleccion_.rmse_val
    fijo = FARBosq(DOM, [1, 7], m.d_).ajustar(X[:N], exogenas=Z[:N])
    assert np.isclose(fijo.seleccion_.rmse_val, m.seleccion_.rmse_val)
    modelos = {"con": m, "sin": sin, "ingenuo": Ingenuo(DOM).ajustar(X[:N])}
    ev = evaluar_modelos(modelos, X, N, DOM, (1, 2), exogenas=Z, calibracion="validacion")
    t = ev["tabla"].query("h == 1 and banda == 'puntual'").set_index("modelo")
    fila = lambda n: t.loc[n]
    assert fila("con").rmse_f < fila("sin").rmse_f and 0.88 < fila("con").picp < 0.99
    with pytest.raises(ValueError):
        evaluar_modelos({"con": m}, X, N, DOM)                     # faltan las exógenas
    otra = pickle.loads(pickle.dumps(m))
    assert np.array_equal(otra.residuos(X[N:], exogenas=Z[N:]), m.residuos(X[N:], exogenas=Z[N:]))


def test_selectores_ko_y_cca_reciben_exogenas(datos):
    X, Z, _ = datos
    for f, C, malla in ((seleccionar_factores, FactoresPredictivos, dict(ks=(1, 3), alphas=(1e-2,))),
                        (seleccionar_canonico, FARCanonico, dict(ks=(1, 3), suavidades=(1e-2,)))):
        arg, sel = f(X[:N], DOM, **malla, exogenas=Z[:N])
        assert sel.rmse_val < f(X[:N], DOM, **malla)[1].rmse_val
        m = C(DOM, **arg).ajustar(X[:N], sel, exogenas=Z[:N])
        assert np.isfinite(m.resumen()["rmse_val"])


def test_exogenas_mal_puestas(datos):
    X, Z, _ = datos
    m = FARBosq(DOM, 1, 2)
    with pytest.raises(ValueError):
        m.ajustar(X[:N], exogenas=Z)                               # filas de más
    m.ajustar(X[:N], exogenas=Z[:N])
    for malas in (None, Z[N:-1], Z[N:][["marca", "domingo"]]):
        with pytest.raises(ValueError):
            m.predecir(X[N:-1], 1, exogenas=malas)
    with pytest.raises(ValueError):
        FARBosq(DOM, 1, 2).ajustar(X[:N]).predecir(X[N:-1], 1, exogenas=Z[N:])


def test_exogenas_calendario():
    Z = exogenas_calendario(["2024-01-01", "2024-01-07", "2024-02-03"], ("dia", "mes", "feriado"),
                            feriados=["2024-01-01"])
    assert Z.shape == (3, 6 + 11 + 1) and set(np.unique(Z)) == {0.0, 1.0}
    assert Z.iloc[0].to_dict() == {**dict.fromkeys(Z.columns, 0.0), "feriado": 1.0}
    assert Z.iloc[1]["domingo"] == 1 and Z.iloc[2]["sabado"] == Z.iloc[2]["mes_02"] == 1
    with pytest.raises(ValueError):
        exogenas_calendario(["2024-01-01"], ("feriado",))
    with pytest.raises(ValueError):
        exogenas_calendario(["2024-01-01"], ("hora",))
