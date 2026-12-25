"""Bandas calibradas con errores de validación, y chequeo de NaN en las entradas."""
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.fit.bandas import limites_banda
from model_times_series_fd.fit.metricas import picp, picp_simultaneo
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import FARCanonico
from model_times_series_fd.models.far.far_ko import FactoresPredictivos
from model_times_series_fd.models.garch_funcional import VarianzaConstante
from model_times_series_fd.models.gemelas import Ingenuo, Media, T1Nivel, T2UltimoValor, T3PorPunto
from model_times_series_fd.pipelines.etapas import (CorreccionSemanal, estacionalidad_semanal,
                                                    evaluar_modelos)
from model_times_series_fd.pipelines.pronostico import pronostico_modelo
from model_times_series_fd.pipelines.rodante import pronostico_rodante
from model_times_series_fd.utils.quadrature import Dominio

G = 12
DOM = Dominio(np.arange(1, G + 1) / G)
MODELOS = {"bosq": lambda: FARBosq(DOM, [1], 3), "bosq_val": lambda: FARBosq(DOM, [1], max_componentes=4),
           "ko": lambda: FactoresPredictivos(DOM, 2, 1e-2, [1, 2]),
           "cca": lambda: FARCanonico(DOM, 2, 1e-2, [1]), "media": lambda: Media(DOM),
           "ingenuo": lambda: Ingenuo(DOM, 7), "T1": lambda: T1Nivel(DOM, [1, 2]),
           "T2": lambda: T2UltimoValor(DOM, [1]), "T3": lambda: T3PorPunto(DOM, [1, 7])}


def far(T, semilla=0):
    rng = np.random.default_rng(semilla)
    L = np.linalg.cholesky(np.exp(-np.abs(DOM.tau[:, None] - DOM.tau) / 0.3) + 1e-8 * np.eye(G))
    X = np.zeros((T + 30, G))
    for t in range(1, T + 30):
        X[t] = 0.4 * X[t - 1].mean() + L @ rng.normal(size=G)
    return X[30:]


@pytest.mark.parametrize("nombre", MODELOS)
def test_errores_de_validacion_son_los_del_reajuste(nombre):
    X = far(120)
    m = MODELOS[nombre]().ajustar(X)
    E = m.residuos_validacion((1, 3), frac_val=0.25, pliegues=2)
    fijo = FARBosq(DOM, [1], m.d_) if nombre == "bosq_val" else MODELOS[nombre]()
    for h in (1, 3):
        esperado = []
        for a, b in ((90, 105), (105, 120)):
            fijo.ajustar(X[:a])
            esperado += [X[t] - fijo.predecir(X[:t - h + 1], h)[-1] for t in range(a, b)]
        assert np.allclose(E[h], esperado)
    assert np.array_equal(m.residuos_validacion(3, 0.25, 2), E[3])


def test_por_defecto_no_cambia_y_opcion_invalida():
    X = far(150)
    m = MODELOS["bosq"]().ajustar(X[:100])
    a = m.intervalos(X[100:], 1, 0.9)
    lo, hi = np.quantile(m.residuos(X[:100]), [0.05, 0.95], axis=0)
    assert np.allclose(a[1], a[0] + lo) and np.allclose(a[2], a[0] + hi)
    b = m.intervalos(X[100:], 1, 0.9, calibracion="validacion")
    c = m.intervalos(X[100:], 1, 0.9, residuos=m.residuos_validacion(), calibracion="validacion")
    assert np.array_equal(b[1], c[1]) and not np.allclose(a[1], b[1])
    with pytest.raises(ValueError):
        m.intervalos(X[100:], calibracion="otra")
    with pytest.raises(RuntimeError):
        MODELOS["bosq"]().residuos_validacion()


def test_validacion_corrige_la_cobertura_de_un_modelo_grande():
    cob = {"entrenamiento": [], "validacion": []}
    for s in range(8):
        X = far(350, s)
        m = FARBosq(DOM, [1, 2, 3], G).ajustar(X[:150])
        for c, v in cob.items():
            v.append([f(X[150:], *pronostico_modelo(m, X, 150, 1, 0.9, t, calibracion=c)[1:])
                      for f, t in ((picp, "puntual"), (picp_simultaneo, "simultaneo"))])
    ent, val = (np.mean(cob[c], axis=0) for c in ("entrenamiento", "validacion"))
    assert (ent < 0.86).all() and (val > 0.87).all()


def test_cuantil_fuera_de_muestra_cubre_lo_nominal_con_pocos_errores():
    rng = np.random.default_rng(0)
    dentro = []
    for _ in range(3000):
        lo, hi = limites_banda(rng.normal(size=(39, 1)), 0.9, fuera_de_muestra=True)
        dentro.append(lo[0] <= rng.normal() <= hi[0])
    assert abs(np.mean(dentro) - 0.9) < 0.02


def test_media_semanal_por_bloque_y_sin_mirar_adelante():
    X = far(210) + 3 * (np.arange(210) % 7)[:, None]
    u = pd.date_range("2024-01-01", periods=210)
    i = 140
    Z, P = X - estacionalidad_semanal(X, u, i), CorreccionSemanal(X, u, i)
    m = FARBosq(DOM, [1], 2).ajustar(Z[:i])
    E = m.residuos_validacion(1, 0.25, 1, P)             # bloque 105..139
    S = estacionalidad_semanal(X, u, 105)
    n = FARBosq(DOM, [1], 2).ajustar((X - S)[:105])
    assert np.allclose(E, (X - S)[105:140] - n.predecir((X - S)[104:139]))
    ev = evaluar_modelos({"b": m}, X, i, DOM, estacional=X - Z, calibracion="validacion",
                         opciones_calibracion={"frac_val": 0.25, "pliegues": 1, "pliegue": P})
    lo, _ = limites_banda(E, 0.95, fuera_de_muestra=True)
    p, li, _ = ev["pronosticos"][("b", 1, "puntual")]
    assert np.allclose(li - p, lo)


def test_rodante_con_validacion_no_usa_el_futuro():
    X = far(120) + (np.arange(120) % 7)[:, None]
    u = pd.date_range("2024-01-01", periods=120)
    kw = dict(ventana=70, horizontes=(1, 2), desestacionalizar=True, calibracion="validacion",
              opciones_calibracion={"frac_val": 0.4, "pliegues": 2})
    cons = {"b": lambda: FARBosq(DOM, [1], 2), "T1": lambda: T1Nivel(DOM, [1])}
    a = pronostico_rodante(cons, X, u, **kw)
    Y = X.copy()
    Y[100:] += 50
    b = pronostico_rodante(cons, Y, u, **kw)
    k = 100 - a["i_ini"]
    for clave, v in a["pronosticos"].items():
        for p, q in zip(v, b["pronosticos"][clave]):
            assert np.isfinite(p).all() and np.array_equal(p[:k + 1], q[:k + 1])
    # el día 90 a h = 1, a mano
    W, uw = X[20:90], u[20:90]
    S = estacionalidad_semanal(W, uw, 70)
    m = FARBosq(DOM, [1], 2).ajustar(W - S)
    E = m.residuos_validacion(1, 0.4, 2, CorreccionSemanal(W, uw, 70))
    _, li, _ = m.intervalos((W - S)[-1:], residuos=E, calibracion="validacion")
    assert np.allclose(a["pronosticos"][("b", 1, "puntual")][1][90 - a["i_ini"]], li[0] + S[70 % 7])


# ---------- NaN ----------
@pytest.mark.parametrize("nombre", MODELOS)
def test_nan_en_las_curvas_da_un_error_claro(nombre):
    X = far(100)
    X[40, 3] = np.nan
    with pytest.raises(ValueError, match="NaN o infinitos.*40"):
        MODELOS[nombre]().ajustar(X)


def test_nan_en_varianza_y_en_cobertura():
    X = far(60)
    N = X.copy()
    N[5, 2] = np.inf
    with pytest.raises(ValueError, match="NaN o infinitos"):
        VarianzaConstante(DOM).ajustar(N)
    N[5, 2] = np.nan
    assert np.isnan(picp(N, X - 1, X + 1)) and np.isnan(picp_simultaneo(X, N - 1, X + 1))
    assert picp(X, X - 1, X + 1) == picp_simultaneo(X, X - 1, X + 1) == 1.0


def test_media_semanal_exige_los_siete_dias():
    with pytest.raises(ValueError, match="días de la semana"):
        estacionalidad_semanal(far(30), pd.date_range("2024-01-01", periods=30), 5)
