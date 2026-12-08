import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.datos import (CACHE_ELECTRICIDAD, RUTA_BEIJING, RUTA_BTC, RUTA_ELECTRICIDAD,
                                         atipicos, cargar_conjunto, corregir_cambio_hora,
                                         leer_electricidad, particion, revisar_curvas)


def test_particion():
    u = pd.date_range("2020-01-01", periods=10, freq="D")
    assert particion(u, "2020-01-08") == 7
    for corte in ("2019-12-31", "2021-01-01"):
        with pytest.raises(ValueError):
            particion(u, corte)


def test_revisar_curvas_y_atipicos():
    u = pd.date_range("2020-01-01", periods=120, freq="D").delete([10, 11])
    X = np.ones((u.size, 24)) + 0.01 * np.random.default_rng(0).normal(size=(u.size, 24))
    X[50] += 5
    r = revisar_curvas(X, u, np.zeros(u.size, bool), i_ini=100)
    assert r["dias_faltantes"] == 2 and r["duplicados"] == 0 and r["prueba"] == u.size - 100
    a = atipicos(X, u, np.arange(1, 25) / 24)
    assert list(a.dia) == [u[50]]


def test_cambio_de_hora_sintetico():
    idx = pd.date_range("2013-03-30", periods=3 * 96, freq="15min")
    s = pd.Series(100.0, index=idx)
    s["2013-03-31 01:00":"2013-03-31 01:45"] = 0.0
    s["2013-03-30 01:00":"2013-03-30 01:15"] = 0.0           # dos cuartos: no es cambio de hora
    c, cambios = corregir_cambio_hora(s)
    assert list(cambios.tipo) == ["hueco"] and c["2013-03-31"].isna().sum() == 4


@pytest.mark.skipif(not (RUTA_ELECTRICIDAD.exists() or CACHE_ELECTRICIDAD.exists()),
                    reason="faltan los datos de electricidad")
def test_electricidad():
    s = leer_electricidad()
    assert len(s.attrs["clientes"]) == 159
    _, cambios = corregir_cambio_hora(s)
    assert (cambios.tipo == "hueco").sum() == 3 and (cambios.tipo == "doble").sum() == 3
    c = cargar_conjunto("electricidad")
    assert c.X.shape == (1096, 24) and c.i_ini == 731 and c.incompleto.sum() == 3
    assert np.isfinite(c.X).all()


@pytest.mark.skipif(not RUTA_BEIJING.exists(), reason="faltan los datos de Beijing")
def test_beijing():
    c = cargar_conjunto("beijing")
    assert c.X.shape == (1461, 24) and c.i_ini == 1096 and np.isfinite(c.X).all()


@pytest.mark.skipif(not RUTA_BTC.exists(), reason="faltan los datos de BTC")
def test_btc_log_vol_sin_pisos():
    c = cargar_conjunto("btc")
    assert c.G == 24 and c.i_ini == 1827 and np.isfinite(c.X).all()
    assert c.X.min() > 0.5 * np.log(1e-12) + 1
    r = c.revisar()
    assert r["duplicados"] == 0 and r["dias_faltantes"] == 0
