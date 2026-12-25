"""Lectura de las series crudas, con archivos chicos escritos por la prueba."""
import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.datos import leer_beijing_quotsoft, leer_demanda_chile, leer_velas


def test_velas_completa_el_calendario(tmp_path):
    i = pd.date_range("2024-01-01 00:10", "2024-01-02 12:00", freq="5min", tz="UTC").delete(3)
    ruta = tmp_path / "v.csv"
    pd.DataFrame({"open_time": i, "volume": np.arange(len(i))}).to_csv(ruta, index=False)
    d = leer_velas(ruta)
    assert len(d) == 2 * 288 and str(d.index.tz) == "UTC"
    assert d["volume"].notna().sum() == len(i) and d["volume"].iloc[2] == 0
    assert np.isnan(d["volume"].iloc[5])                 # la vela borrada queda NA


def test_velas_rechaza_duplicados(tmp_path):
    ruta = tmp_path / "v.csv"
    pd.DataFrame({"open_time": ["2024-01-01 00:00:00+00:00"] * 2, "volume": [1, 2]}).to_csv(ruta, index=False)
    with pytest.raises(ValueError):
        leer_velas(ruta)


def test_demanda_chile_dias_de_25_y_23_horas(tmp_path):
    def mes(nombre, dias):
        pd.DataFrame([(f, h, v) for f, H in dias for h, v in H],
                     columns=["fecha", "hora", "demanda"]).to_csv(tmp_path / nombre, index=False)

    normal = [(h, float(h)) for h in range(1, 25)]
    mes("demanda_real_2022_04.csv", [("2022-04-01", normal),
                                     ("2022-04-02", normal + [(25, 25.0)]), ("2022-04-03", normal)])
    d = leer_demanda_chile(tmp_path)
    assert len(d) == 73 and d["demanda"].notna().all()
    assert list(d["demanda"].iloc[24:49]) == list(range(1, 26))   # en orden: 24 es la 1ª 23:00

    (tmp_path / "demanda_real_2022_04.csv").unlink()
    mes("demanda_real_2022_09.csv", [("2022-09-10", normal), ("2022-09-11", normal[1:]),
                                     ("2022-09-12", normal)])
    d = leer_demanda_chile(tmp_path)
    assert len(d) == 71 and d["demanda"].notna().all()
    assert d.index[24] == pd.Timestamp("2022-09-11 01:00", tz="America/Santiago")


def test_demanda_chile_sin_archivos(tmp_path):
    with pytest.raises(FileNotFoundError):
        leer_demanda_chile(tmp_path)


def test_quotsoft_filtra_variable_y_completa(tmp_path):
    def dia(f, horas):
        filas = [(f, h, t, k * h) for h in horas for t, k in (("PM2.5", 1), ("AQI", 100))]
        pd.DataFrame(filas, columns=["date", "hour", "type", "万柳"]).to_csv(
            tmp_path / f"beijing_all_{f}.csv", index=False, encoding="utf-8")

    dia(20200101, range(24))
    dia(20200103, range(1, 24))
    (tmp_path / "beijing_all_20200104.csv").write_text("<html>404</html>", encoding="utf-8")
    d = leer_beijing_quotsoft(ruta=tmp_path)
    assert len(d) == 72 and list(d.columns) == ["万柳"]
    assert d["万柳"].isna().sum() == 25                   # el día 2 y la hora 0 del día 3
    assert d.loc["2020-01-01 05:00", "万柳"] == 5
