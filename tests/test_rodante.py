import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.pipelines.rodante import pronostico_rodante, tabla_rodante

TAU = np.linspace(0, 1, 12)


def serie(n=300, seed=0):
    rng = np.random.default_rng(seed)
    xi = np.zeros((n, 2))
    for t in range(1, n):
        xi[t] = 0.6 * xi[t - 1] + rng.standard_normal(2)
    base = np.vstack([np.sin(np.pi * TAU), np.cos(np.pi * TAU)])
    return xi @ base + 0.05 * rng.standard_normal((n, TAU.size))


def test_alineacion_y_referencias():
    X = serie()
    por_h, diag = pronostico_rodante(X, TAU, 90, (1, 2, 3), origenes=range(100, 150))
    for h, r in por_h.items():
        assert np.array_equal(r["objetivo"], np.arange(100, 150) + h)
        assert np.array_equal(r["obs"], X[r["objetivo"]])
        assert np.array_equal(r["persistencia"], X[100:150])
        assert np.allclose(r["media"][0], X[100 - 89:101].mean(0))     # media de la ventana
        assert np.all(r["ls"] >= r["li"])
    assert len(diag) == 50 and (diag.radio_espectral < 1).all()


def test_sin_futuro():
    X = serie()
    a, _ = pronostico_rodante(X, TAU, 90, (1, 2), origenes=[120])
    Y = X.copy()
    Y[121:] += 7.0
    b, _ = pronostico_rodante(Y, TAU, 90, (1, 2), origenes=[120])
    for h in (1, 2):
        assert np.allclose(a[h]["FAR"], b[h]["FAR"])


def test_gana_a_la_media_en_proceso_dependiente():
    X = serie()
    por_h, _ = pronostico_rodante(X, TAU, 90, (1,), origenes=range(89, 299), rezagos=1)
    tab, ven = tabla_rodante(por_h, TAU, w=30)
    r = tab.set_index("modelo")["rmse_f"]
    assert r["FAR"] < r["media"] and r["FAR"] < r["persistencia"]
    assert {"FAR", "media", "cero", "persistencia"} == set(ven.modelo)


def test_tramo_por_fechas():
    from model_times_series_fd.pipelines.rodante import origenes_tramo
    u = pd.date_range("2024-01-01", periods=300, freq="D", tz="UTC")
    o = origenes_tramo(u, "2024-06-01", "2024-06-30", ventana=90, H=3)
    i = u.get_loc(pd.Timestamp("2024-06-01", tz="UTC"))
    assert o[0] == i - 1                                     # primer objetivo h=1 = inicio
    assert o[-1] + 3 == u.get_loc(pd.Timestamp("2024-06-30", tz="UTC"))
    with pytest.raises(ValueError):
        origenes_tramo(u, "2024-02-01", "2024-03-01", ventana=90, H=1)


def test_fabrica_de_otro_modelo():
    from model_times_series_fd.models.far.far_ko import FactoresPredictivos
    X = serie()
    por_h, diag = pronostico_rodante(X, TAU, 90, (1, 2), origenes=range(100, 120),
                                     fabrica=lambda: FactoresPredictivos(TAU, k=2))
    assert por_h[2]["FAR"].shape == (20, TAU.size) and (diag.d == 2).all()


def test_origenes_invalidos():
    with pytest.raises(ValueError):
        pronostico_rodante(serie(), TAU, 90, (1,), origenes=[10])


def test_farbosq_en_el_esquema_rodante():
    from model_times_series_fd.models.far.far_bosq import FARBosq
    X = serie()
    por_h, diag = pronostico_rodante(X, TAU, 90, (1, 2), origenes=range(100, 110),
                                     fabrica=lambda: FARBosq(TAU, 1, 2))
    assert por_h[1]["FAR"].shape == (10, TAU.size) and (diag.d == 2).all()


def test_fabrica_canonico():
    from model_times_series_fd.models.far.far_cca import FARCanonico
    X = serie()
    por_h, diag = pronostico_rodante(X, TAU, 90, (1,), origenes=range(100, 110),
                                     fabrica=lambda: FARCanonico(TAU, k=2))
    assert por_h[1]["FAR"].shape == (10, TAU.size)
    assert ((diag.var_explicada > 0) & (diag.var_explicada <= 1)).all()
