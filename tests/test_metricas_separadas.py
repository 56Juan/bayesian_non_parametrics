"""Separación del error entre la base y el modelo."""

import numpy as np
import pytest

from model_times_series_fd.bases.bsplines import BaseBSpline
from model_times_series_fd.fit.metricas import (
    METRICAS_A, METRICAS_B, descomponer_rmse, evaluar, evaluar_separado)


@pytest.fixture
def datos():
    rng = np.random.default_rng(0)
    tau = np.linspace(0.0, 1.0, 24)
    base = BaseBSpline(tau, 8)
    obs = rng.normal(size=(40, tau.size)).cumsum(axis=1)
    rep = base.suavizar(obs)
    pred = base.suavizar(rep + rng.normal(size=rep.shape))  # en el espacio de la base
    return tau, obs, rep, pred


def test_descomposicion_suma_con_base_no_ortonormal(datos):
    tau, obs, rep, pred = datos
    d = descomponer_rmse(obs, rep, pred, tau)
    assert d["cruzado"] == pytest.approx(0.0, abs=1e-9)
    assert d["rmse_total"] ** 2 == pytest.approx(d["rmse_base"] ** 2 + d["rmse_modelo"] ** 2)
    assert d["prop_base"] + d["prop_modelo"] == pytest.approx(1.0)


def test_cruzado_avisa_si_el_pronostico_sale_de_la_base(datos):
    tau, obs, rep, pred = datos
    d = descomponer_rmse(obs, rep, pred + 0.5 * (obs - rep), tau)
    assert abs(d["cruzado"]) > 1e-3


def test_truncamiento_y_dinamica_suman(datos):
    tau, obs, rep, _ = datos
    w = BaseBSpline(tau, 8).dominio.w
    mu = rep.mean(axis=0)
    _, _, Vt = np.linalg.svd((rep - mu) * np.sqrt(w), full_matrices=False)
    V = Vt[:2].T / np.sqrt(w)[:, None]                    # autofunciones, V' W V = I
    trunc = mu + ((rep - mu) * w) @ V @ V.T
    pred = mu + np.random.default_rng(1).normal(size=(len(rep), 2)) @ V.T
    d = descomponer_rmse(obs, rep, pred, tau, X_trunc=trunc)
    assert d["cruzado_modelo"] == pytest.approx(0.0, abs=1e-9)
    assert d["prop_base"] + d["prop_trunc"] + d["prop_din"] == pytest.approx(1.0)


def test_evaluar_separado_coincide_con_evaluar(datos):
    tau, obs, rep, pred = datos
    li, ls = pred - 2.0, pred + 2.0
    t = evaluar_separado(obs, rep, pred, tau, li, ls)
    assert list(t.index) == METRICAS_A + METRICAS_B
    assert t["modelo"].to_dict() == pytest.approx(evaluar(rep, pred, tau, li, ls))
    assert t["total"].to_dict() == pytest.approx(evaluar(obs, pred, tau, li, ls))
    assert t.loc[METRICAS_A, "base"].to_dict() == pytest.approx(evaluar(obs, rep, tau))
    assert t.loc[METRICAS_B, "base"].isna().all()
    assert t.loc["mpiw", "delta"] == 0.0
    a = t.loc[METRICAS_A]
    assert ((a["total"] <= a["base"] + a["modelo"] + 1e-12)
            & (a["total"] >= (a["base"] - a["modelo"]).abs() - 1e-12)).all()


def test_evaluar_separado_sin_banda(datos):
    tau, obs, rep, pred = datos
    assert list(evaluar_separado(obs, rep, pred, tau).index) == METRICAS_A
