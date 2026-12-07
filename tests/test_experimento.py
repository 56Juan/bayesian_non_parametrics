import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.graphics import far as graf
from model_times_series_fd.pipelines.experimento import (
    Configuracion, _hiperparametros, configuracion_como_tabla, ejecutar, preparar_curvas, resumen)


@pytest.fixture(scope="module")
def velas():
    idx = pd.date_range("2024-01-01", periods=288 * 160, freq="5min", tz="UTC")
    rng = np.random.default_rng(0)
    p = 100 * np.exp(np.cumsum(0.001 * rng.standard_normal(len(idx))))
    return pd.DataFrame({"open": p, "close": p, "hueco": False}, index=idx)


def test_tramo_y_suavizado_solo_con_la_primera_ventana(velas):
    cfg = Configuracion("2024-02-01", "2024-05-31", 60, curva="log_apertura",
                        frecuencia="1h", base="bspline")
    X, u, tau, J = preparar_curvas(velas, cfg)
    assert u[0] == pd.Timestamp("2024-02-01", tz="UTC") and u[-1] == pd.Timestamp("2024-05-31", tz="UTC")
    assert X.shape == (len(u), 24) and 4 <= J <= 12
    velas2 = velas.copy()
    velas2.loc["2024-04-15":, "close"] *= 1.5                 # cambiar despues de la primera ventana
    assert preparar_curvas(velas2, cfg)[3] == J


@pytest.mark.parametrize("metodo", ["bosq", "ko"])
def test_ejecutar_y_resumen(velas, metodo):
    cfg = Configuracion("2024-02-01", "2024-05-31", 60, metodo=metodo, frecuencia="1h")
    res = ejecutar(velas, cfg)
    n = len(res["X"])
    assert len(res["diag"]) == n - 60 + 1 - 3
    assert res["por_h"][1]["objetivo"][0] == 60                # primer pronostico: dia siguiente a la ventana
    s = resumen(res)
    assert list(s.index) == [1, 2, 3] and (s["FAR/cero"] > 0).all()
    t = configuracion_como_tabla(res)
    assert t["metodo"] == metodo and t["origenes"] == len(res["diag"])
    graf.dia_pronosticado(res)
    graf.error_relativo_diario(res)
    graf.diagnostico_reajustes(res)
    graf.cobertura_por_ventana(res)


def test_tramo_demasiado_corto(velas):
    with pytest.raises(ValueError):
        preparar_curvas(velas, Configuracion("2024-02-01", "2024-02-20", 60, frecuencia="1h"))
    with pytest.raises(ValueError):
        Configuracion("2024-02-01", "2024-05-31", 60, metodo="otro")


def test_graficos_nuevos(velas):
    res = ejecutar(velas, Configuracion("2024-02-01", "2024-05-31", 60, frecuencia="1h"))
    graf.linea_de_tiempo(res, velas)
    graf.pronostico_en_secuencia(res, dias=5)
    graf.resumen_visual({"a": resumen(res), "b": resumen(res)})


def test_dos_modos_para_los_componentes_del_far(velas):
    base = dict(inicio="2024-02-01", fin="2024-05-31", ventana=60, frecuencia="1h", p_max=8)
    cfg_p, cfg_v = Configuracion(**base), Configuracion(**base, criterio="varianza", varianza=0.9)
    X, u, tau, _ = preparar_curvas(velas, cfg_p)
    hp = _hiperparametros(X[:60], tau, cfg_p)                       # prediccion (por defecto)
    assert hp["p"] == min(hp["tabla"], key=hp["tabla"].get) and set(hp["tabla"]) <= set(range(1, 9))
    hv = _hiperparametros(X[:60], tau, cfg_v)
    acum = np.array([hv["tabla"][k] for k in sorted(hv["tabla"])])
    assert hv["p"] == min(int(np.searchsorted(acum, 0.9 - 1e-12)) + 1, 8)
    res = ejecutar(velas, cfg_v)
    t = configuracion_como_tabla(res)
    assert t["criterio"] == "varianza" and t["p"] == hv["p"]
    with pytest.raises(ValueError):
        Configuracion(**base, criterio="otro")
    with pytest.raises(ValueError):
        Configuracion(**base, varianza=1.5)
