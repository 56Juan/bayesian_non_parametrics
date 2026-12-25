"""Cambio de hora, imputación, selección y carga de los conjuntos."""
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.analisis import (a_curvas, a_escala_original, a_reloj_local,
                                            cargar_conjunto, columnas_activas, fraccion_faltante,
                                            huecos, imputar_pchip, imputar_vecinos, logaritmo,
                                            particion, resumen_atipicos, resumen_por_dia,
                                            revisar_curvas, seleccionar, transformar)


def horaria(dias=10, f=lambda t: 100 + 10 * np.sin(2 * np.pi * t / 24), inicio="2024-01-01"):
    i = pd.date_range(inicio, periods=24 * dias, freq="1h")
    return pd.DataFrame({"y": f(np.arange(24 * dias, dtype=float))}, index=i)


# ---------- cambio de hora ----------
def test_reloj_local_dias_de_25_y_23_horas():
    # Chile 2022: el 2 de abril tiene 25 h (se repite 23:00) y el 11 de septiembre 23 h (falta 00:00)
    for ini, fin, n in (("2022-04-01", "2022-04-04", 73), ("2022-09-10", "2022-09-13", 71)):
        i = pd.date_range(ini, fin, freq="1h", inclusive="left", tz="America/Santiago")
        assert len(i) == n
        D = a_reloj_local(pd.DataFrame({"y": np.arange(n, dtype=float)}, index=i))
        assert len(D) == 72 and D.index.tz is None and (D.resample("D").size() == 24).all()
        if n == 73:                                      # instantes 47 y 48: las dos 23:00
            assert D.loc["2022-04-02 23:00", "y"] == 47.5 and D["y"].notna().all()
        else:
            assert list(D.index[D["y"].isna()]) == [pd.Timestamp("2022-09-11 00:00")]


def test_reloj_local_sin_zona_no_cambia():
    df = horaria(2)
    assert a_reloj_local(df) is df


def test_a_curvas_orden_y_columnas():
    C = a_curvas(horaria(3, f=lambda t: t)["y"])
    assert C.shape == (3, 24) and C.columns[0] == "00:00" and C.columns[-1] == "23:00"
    assert np.array_equal(C.to_numpy().ravel(), np.arange(72))


# ---------- imputación ----------
def test_pchip_rellena_y_no_toca_lo_observado():
    df = horaria(6, f=lambda t: 5 + 2 * t)               # recta: PCHIP es exacta
    con = df.copy()
    con.iloc[50:55] = np.nan
    r = imputar_pchip(con)
    assert np.allclose(r, df)
    assert con["y"].isna().sum() == 5                    # la entrada no cambia


def test_pchip_no_sobrepasa_los_bordes_del_hueco():
    df = horaria(6)
    con = df.copy()
    con.iloc[60:70] = np.nan
    v = imputar_pchip(con)["y"].iloc[60:70]
    a, b = sorted((df["y"].iloc[59], df["y"].iloc[70]))
    assert ((v >= a - 1e-9) & (v <= b + 1e-9)).all()


def test_pchip_deja_dias_sobre_el_umbral_y_los_extremos():
    df = horaria(6)
    df.iloc[0:2] = np.nan                                # borde inicial: no se extrapola
    df.iloc[48:70] = np.nan                              # 22 de 24 horas > 0.75
    r = imputar_pchip(df, umbral=0.75)["y"]
    assert r.iloc[0:2].isna().all() and r.iloc[48:70].isna().all()
    assert fraccion_faltante(df).iloc[2, 0] == pytest.approx(22 / 24)


def test_pchip_log_da_positivos_y_media_geometrica():
    df = horaria(4, f=lambda t: np.exp(0.1 * t))
    con = df.copy()
    con.iloc[40:43] = np.nan
    assert np.allclose(imputar_pchip(con, log=True), df)  # recta en log


def test_vecinos_media_de_dias_completos_mas_nivel():
    dia = np.arange(24.0)
    Z = np.stack([dia, dia + 2, dia, dia + 4, dia])
    df = pd.DataFrame({"y": Z.ravel()}, index=pd.date_range("2024-01-01", periods=120, freq="1h"))
    con = df.copy()
    con.iloc[48:72] = np.nan                             # día 2 vacío: media de los días 1 y 3
    assert np.allclose(imputar_vecinos(con)["y"].iloc[48:72], dia + 3)
    con.iloc[48:50, 0] = dia[:2] + 10                     # dos horas observadas fijan el nivel
    r = imputar_vecinos(con)["y"].iloc[48:72]
    assert np.allclose(r, dia + 10)


def test_vecinos_salta_dias_incompletos_y_respeta_paso():
    dia = np.arange(24.0)
    Z = np.stack([dia + k for k in range(5)])
    df = pd.DataFrame({"y": Z.ravel()}, index=pd.date_range("2024-01-01", periods=120, freq="1h"))
    df.iloc[48:72] = np.nan
    df.iloc[30] = np.nan                                 # día 1 incompleto: se usa el día 0
    r = imputar_vecinos(df)["y"]
    assert np.allclose(r.iloc[48:72], dia + (0 + 3) / 2)
    assert np.isnan(r.iloc[30])                          # bajo el umbral: no le toca
    assert np.allclose(imputar_vecinos(df, paso=2)["y"].iloc[48:72], dia + (0 + 4) / 2)


# ---------- descriptivo, selección y escala ----------
def test_huecos_y_resumen_por_dia():
    df = horaria(3)
    df.iloc[5:8] = np.nan
    df.iloc[24:48] = np.nan
    h = huecos(df["y"])
    assert list(h["largo"]) == [3, 24] and h["inicio"].iloc[0] == df.index[5]
    r = resumen_por_dia(df).loc["y"]
    assert (r["completos"], r["incompletos"], r["vacios"]) == (1, 1, 1)


def test_atipicos_y_seleccion():
    df = horaria(5)
    df["z"] = 1.0
    df.loc["2024-01-03", "z"] = 0.0                      # un día en cero
    df.iloc[7, 0] = 1e4
    assert resumen_atipicos(df).loc["y", "n_atipicos"] == 1
    assert columnas_activas(df) == ["y"]
    s = seleccionar(df, "2024-01-02", "2024-01-03", ["y"])
    assert len(s) == 48 and list(s.columns) == ["y"]


def test_escala_ida_y_vuelta():
    X = np.abs(np.random.default_rng(0).normal(size=(4, 6))) + 0.1
    assert np.allclose(a_escala_original(transformar(X, "log"), "log"), X)
    Y = a_escala_original(X)
    assert np.array_equal(Y, X) and Y is not X
    assert np.allclose(logaritmo(pd.DataFrame(X)), transformar(X, "log"))
    assert np.array_equal(transformar(X, None), X)
    for malo in ((-X, "log"), (X, "raiz")):
        with pytest.raises(ValueError):
            transformar(*malo)
    with pytest.raises(ValueError):
        a_escala_original(X, "raiz")


# ---------- conjuntos ----------
def test_cargar_conjunto(tmp_path):
    C = a_curvas(horaria(10)["y"])
    C.to_csv(tmp_path / "curvas_beijing.csv")
    M = (C * 0).astype(int)
    M.iloc[3, 5] = 1
    M.to_csv(tmp_path / "imputados_beijing.csv")
    c = cargar_conjunto("beijing", ruta=tmp_path)
    assert c.X.shape == (10, 24) and c.G == 24 and c.i_ini == 8
    assert np.allclose(c.tau, np.arange(1, 25) / 24) and np.allclose(c.X, C)
    assert list(np.flatnonzero(c.incompleto)) == [3]
    assert cargar_conjunto("beijing", "2024-01-04", tmp_path).i_ini == 3
    r = c.revisar()
    assert r["dias_faltantes"] == 0 and r["incompletos"] == 1 and r["prueba"] == 2
    with pytest.raises(ValueError):
        cargar_conjunto("otra", ruta=tmp_path)


def test_revisar_curvas_detecta_problemas():
    u = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-05"])
    X = np.ones((4, 3))
    X[1, 1] = np.nan
    r = revisar_curvas(X, u)
    assert (r["dias_faltantes"], r["duplicados"], r["no_finitos"]) == (2, 1, 1)
    with pytest.raises(ValueError):
        particion(u, "2023-01-01")
