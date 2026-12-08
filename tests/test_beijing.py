import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import curvas_beijing
from model_times_series_fd.datos import leer_beijing


def _escribir(ruta, estacion, valores):
    t = pd.date_range("2013-03-01", periods=len(valores), freq="1h")
    pd.DataFrame({"No": range(1, len(t) + 1), "year": t.year, "month": t.month, "day": t.day,
                  "hour": t.hour, "PM2.5": valores, "station": estacion}).to_csv(
        ruta / f"PRSA_Data_{estacion}_x.csv", index=False)


@pytest.fixture
def carpeta(tmp_path):
    a = np.arange(48, dtype=float) + 10
    b = a + 2
    a[5] = np.nan                    # una estación falta: el promedio usa la otra
    a[30] = b[30] = np.nan           # ninguna estación: se interpola
    _escribir(tmp_path, "A", a)
    _escribir(tmp_path, "B", b)
    return tmp_path


def test_forma_tau_y_promedio(carpeta):
    D = leer_beijing(carpeta)
    assert D.shape == (48, 2)
    X, u, tau, inc = curvas_beijing(D, log=False)
    assert X.shape == (2, 24) and len(u) == 2
    np.testing.assert_allclose(tau, np.arange(1, 25) / 24)
    assert X[0, 0] == 11.0           # (10 + 12) / 2
    assert X[0, 5] == 17.0           # sólo la estación B
    assert X[1, 6] == pytest.approx((X[1, 5] + X[1, 7]) / 2)
    assert inc.tolist() == [False, True]


def test_log_y_subconjunto(carpeta):
    D = leer_beijing(carpeta)
    X, *_ = curvas_beijing(D, estaciones=["B"])
    assert X[0, 0] == pytest.approx(np.log(12.0))


def test_carpeta_vacia(tmp_path):
    with pytest.raises(FileNotFoundError):
        leer_beijing(tmp_path)
