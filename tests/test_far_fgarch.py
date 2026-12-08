import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.graphics import fgarch as graf
from model_times_series_fd.pipelines.far_fgarch import ajustar_far_fgarch
from model_times_series_fd.pipelines.fgarch import n_entrenamiento


def _datos(n=260, G=24, semilla=0):
    rng = np.random.default_rng(semilla)
    tau = np.arange(1, G + 1) / G
    forma = 1 + np.sin(np.pi * tau)
    Y, s2 = np.zeros((n, G)), np.ones(n)
    for t in range(1, n):
        s2[t] = 0.1 + 0.2 * np.mean(Y[t - 1] ** 2 / forma) + 0.7 * s2[t - 1]
        Y[t] = 0.3 * Y[t - 1].mean() + np.sqrt(s2[t] * forma) * rng.standard_normal(G)
    u = pd.date_range("2024-01-01", periods=n, freq="1D", tz="UTC")
    return Y, u, tau


def test_sin_look_ahead_y_salidas():
    Y, u, tau = _datos()
    corte = u[200]
    r = ajustar_far_fgarch(Y, u, tau, corte, candidatos=(4,))
    Y2 = Y.copy()
    Y2[r["n_ent"]:] *= 3.0                               # cambiar la prueba no mueve parametros
    r2 = ajustar_far_fgarch(Y2, u, tau, corte, candidatos=(4,))
    np.testing.assert_allclose(r["varianzas"]["fgarch"].A_, r2["varianzas"]["fgarch"].A_)
    np.testing.assert_allclose(r["far"].mu_, r2["far"].mu_)
    assert r["diag"]["n_prueba"] == len(Y) - r["n_ent"]
    assert set(r["tabla"].varianza) == {"homocedastica", "ewma_0.94", "escalar", "fgarch"}
    # sigma^2 un paso en la fila t solo usa e hasta t-1
    s2 = r["s2"]["fgarch"]
    mv = r["varianzas"]["fgarch"]
    np.testing.assert_allclose(mv.varianza_en_muestra(r["E"][:150])[-1], s2[149])


def test_graficos_corren():
    Y, u, tau = _datos()
    r = ajustar_far_fgarch(Y, u, tau, u[200], candidatos=(4,))
    for f in (graf.autofunciones_far, graf.parametros_fgarch, graf.volatilidad_en_el_tiempo,
              graf.perfiles_de_volatilidad, graf.dias_con_banda, graf.acf_cuadrados, graf.metricas_varianza):
        f(r)
    matplotlib.pyplot.close("all")


def test_dos_modos_del_far_en_el_pipeline():
    Y, u, tau = _datos()
    rp = ajustar_far_fgarch(Y, u, tau, u[200], p_max=5, candidatos=(3,), criterio_far="prediccion")
    rv = ajustar_far_fgarch(Y, u, tau, u[200], p_max=5, candidatos=(3,),
                            criterio_far="varianza", varianza_far=0.8)
    assert rp["diag"]["criterio_far"] == "prediccion" and set(rp["tabla_p"]) <= set(range(1, 6))
    assert rp["far"].d_ == min(rp["tabla_p"], key=rp["tabla_p"].get) == rp["diag"]["p"]
    acum = np.array([rv["tabla_p"][k] for k in sorted(rv["tabla_p"])])
    assert rv["diag"]["criterio_far"] == "varianza" and np.all(np.diff(acum) >= 0)
    assert rv["far"].d_ == min(int(np.searchsorted(acum, 0.8 - 1e-12)) + 1, 5)      # tope p_max
    with pytest.raises(ValueError):
        ajustar_far_fgarch(Y, u, tau, u[200], criterio_far="otro")


def test_base_fpca_del_fgarch_en_el_pipeline_sin_look_ahead():
    Y, u, tau = _datos()
    kw = dict(candidatos=(3, 4), base="fpca", criterio_M="varianza", varianza_M=0.5)
    r = ajustar_far_fgarch(Y, u, tau, u[200], **kw)
    fg = r["varianzas"]["fgarch"]
    d = r["diag"]
    assert d["base"] == "fpca" and d["criterio_M"] == "varianza" and fg.M == d["M"] <= 4
    assert d["estimador"] == "mco" and d["intercepto"] == "media" and np.isfinite(d["lyapunov_fgarch"])
    assert set(r["tabla_M"]) <= {1, 2, 3, 4}
    Y2 = Y.copy()
    Y2[r["n_ent"]:] *= 3.0                                # la base sale solo del entrenamiento
    fg2 = ajustar_far_fgarch(Y2, u, tau, u[200], **kw)["varianzas"]["fgarch"]
    np.testing.assert_allclose(fg.Phi, fg2.Phi)
    graf.parametros_fgarch(r)
    matplotlib.pyplot.close("all")


def test_estimador_qml_disponible_en_el_pipeline():
    Y, u, tau = _datos()
    r = ajustar_far_fgarch(Y, u, tau, u[200], candidatos=(3,), estimador="qml")
    fg = r["varianzas"]["fgarch"]
    assert r["diag"]["estimador"] == "qml" and fg.qml_ is not None
    with pytest.raises(ValueError):                       # el QML exige una base no negativa
        ajustar_far_fgarch(Y, u, tau, u[200], candidatos=(3,), estimador="qml", base="fpca")


def test_corte_con_o_sin_zona_horaria():
    u = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    assert n_entrenamiento(u, "2024-01-04") == n_entrenamiento(u, u[3]) == 3
    assert n_entrenamiento(u, pd.Timestamp("2024-01-04")) == 3
    assert n_entrenamiento(u.tz_localize(None), u[3]) == 3
