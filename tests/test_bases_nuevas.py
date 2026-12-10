"""Splinets, wavelets y tramos: propiedades y comparacion contra R.

Las referencias de R estan en tests/datos_r (las genera tests/datos_r/generar_fixtures.R con
Splinets 1.5.1 y wavelets 0.3.0.2); estos tests no llaman a R.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from model_times_series_fd.bases import BaseBSpline, BaseSplinet, BaseTramos, BaseWavelet, elegir_K
from model_times_series_fd.bases.splinets.splinet import METODOS
from model_times_series_fd.bases.wavelets.wavelet import filtro

DATOS_R = Path(__file__).parent / "datos_r"
TIPO_A_METODO = {v: k for k, v in METODOS.items()}


def grilla(G):
    return np.arange(1, G + 1) / G


def leer(nombre):
    return pd.read_csv(DATOS_R / nombre).to_numpy()


# borde: "p0" cero, "p1" periodica, "e" extendido (n = nudos en [tau_1, tau_G])
CASOS_SPLINET = [(G, n, t, p) for G, ns in [(24, (12, 13, 25)), (288, (40, 49))]
                 for n in ns for t in ("spnt", "gsob", "twob") for p in ("p0", "p1")] + \
    [(G, n, t, "e") for G, ns in [(24, (9, 12)), (288, (21, 33))]
     for n in ns for t in ("spnt", "gsob", "twob")]


def splinet(G, n, tipo, p):
    return BaseSplinet(grilla(G), n_nudos=n, metodo=TIPO_A_METODO[tipo], periodica=p == "p1",
                       borde="extendido" if p == "e" else "cero")


# --- splinets ---

@pytest.mark.parametrize("G,n,tipo,p", CASOS_SPLINET)
def test_splinet_igual_a_r(G, n, tipo, p):
    b = splinet(G, n, tipo, p)
    base = f"splinet_G{G}_n{n}_{tipo}_{p}"
    assert np.allclose(b.Phi, leer(base + ".csv"), atol=1e-10, rtol=0)
    sop = pd.read_csv(DATOS_R / f"{base}_soportes.csv")
    for j, s in enumerate(b.soportes_):
        r = sop[sop.funcion == j + 1][["nudo_ini", "nudo_fin"]].to_numpy() - 1
        assert np.allclose(np.sort(b.nudos[r], axis=0), s)


@pytest.mark.parametrize("G,n,tipo,p", CASOS_SPLINET)
def test_splinet_ortonormal_en_l2_continuo(G, n, tipo, p):
    b = splinet(G, n, tipo, p)
    I = np.eye(b.K)
    if tipo == "gsob" and p == "p1":       # R usa la Gram en banda: no queda ortonormal
        assert not np.allclose(b.gram_continuo_, I, atol=1e-6)
    else:
        assert np.allclose(b.gram_continuo_, I, atol=1e-10)


@pytest.mark.parametrize("metodo", list(METODOS))
def test_splinet_localidad_y_borde_cero(metodo):
    tau = grilla(288)
    b = BaseSplinet(tau, n_nudos=49, metodo=metodo, borde="cero")
    for j, s in enumerate(b.soportes_):
        dentro = np.zeros(tau.size, bool)
        for ini, fin in s:
            dentro |= (tau >= ini - 1e-12) & (tau <= fin + 1e-12)
        assert np.all(np.abs(b.Phi[~dentro, j]) < 1e-12)
    largos = np.array([np.sum(s[:, 1] - s[:, 0]) for s in b.soportes_]) / (tau[-1] - tau[0])
    if metodo == "splinet":            # red diadica: la mitad en el nivel mas fino
        assert np.median(largos) < 0.15
    elif metodo == "bilateral":        # crece desde ambos extremos hacia el centro
        assert np.median(largos) < 0.5
    else:                              # Gram-Schmidt: todos parten del borde izquierdo
        assert all(s[0, 0] == b.nudos[0] for s in b.soportes_)
    assert np.allclose(b.Phi[[0, -1]], 0)                     # no periodica: nula en los bordes


def test_splinet_reconstruccion_exacta():
    rng = np.random.default_rng(0)
    b = BaseSplinet(grilla(48), K=12, borde="cero")
    x = b.Phi @ rng.standard_normal(12)
    assert np.allclose(b.suavizar(x), x, atol=1e-10)
    tau = grilla(24)
    p = BaseSplinet(tau, K=24, metodo="bilateral", periodica=True)   # K = G: interpola
    x = rng.standard_normal(24)
    assert np.allclose(p.suavizar(x), x, atol=1e-8)


def test_splinet_extendido_es_el_espacio_bspline():
    tau = grilla(24)
    x = np.random.default_rng(3).standard_normal((5, 24))
    for metodo in METODOS:
        b = BaseSplinet(tau, K=12, metodo=metodo)
        assert b.K == 12 and b.nudos[0] < tau[0] and b.nudos[-1] > tau[-1]
        assert np.allclose(b.suavizar(x), BaseBSpline(tau, 12).suavizar(x), atol=1e-9)
        assert np.allclose(b.suavizar(np.c_[1 + tau].T), 1 + tau, atol=1e-10)   # sin borde nulo
    with pytest.raises(ValueError):
        BaseSplinet(tau, K=9, borde="otro")


def test_splinet_parametros():
    tau = grilla(24)
    assert BaseSplinet(tau, K=9).nudos.size == 13                    # extendido: 7 + 2 * 3
    assert BaseSplinet(tau, K=9, borde="cero").nudos.size == 13
    assert BaseSplinet(tau, K=12, periodica=True).nudos.size == 13
    with pytest.raises(ValueError):
        BaseSplinet(tau, n_nudos=13, K=9)
    with pytest.raises(ValueError):
        BaseSplinet(tau, n_nudos=13, metodo="otro")


# --- wavelets ---

CASOS_WAVELET = [(24, f, J) for f in ("haar", "d4", "d6", "la8", "la10", "c6") for J in (1, 3)] + \
    [(288, f, 5) for f in ("haar", "d4", "la8", "c6")]


def tol_r(familia):
    return 1e-6 if familia == "c6" else 1e-10     # el c6 de R trae un coeficiente redondeado


@pytest.mark.parametrize("familia", ["haar", "d4", "d6", "la8", "la10", "c6"])
def test_wavelet_filtros_igual_a_r(familia):
    g, h = filtro(familia)
    r = leer(f"filtro_{familia}.csv")
    assert np.allclose(np.c_[g, h], r, atol=tol_r(familia), rtol=0)


@pytest.mark.parametrize("G,familia,J", CASOS_WAVELET)
def test_wavelet_igual_a_r(G, familia, J):
    b = BaseWavelet(grilla(G), familia, J)
    assert np.allclose(b.T_, leer(f"wavelet_G{G}_{familia}_J{J}.csv"), atol=tol_r(familia), rtol=0)
    assert np.allclose(b.T_ @ b.T_.T, np.eye(G), atol=1e-10)
    assert np.isclose(b.escala, np.sqrt(G - 1))


def test_wavelet_escala_casi_ortonormal():
    tau = grilla(24)
    b = BaseWavelet(tau, "la8", 3)
    d = np.abs(b.gram_ - np.eye(24))
    assert d.max() < 0.5 and np.allclose(np.sort(np.linalg.eigvalsh(b.gram_))[2:], 1)


@pytest.mark.parametrize("familia", ["haar", "d4", "la8", "c6"])
def test_wavelet_ortonormal_y_reconstruccion(familia):
    G = 48
    tau = grilla(G)
    uniforme = np.r_[2.0, np.ones(G - 2), 2.0]                 # deshace el trapecio
    b = BaseWavelet(tau, familia, 3, pesos_tau=uniforme)
    assert np.allclose(b.gram_, np.eye(G), atol=1e-10)
    x = np.random.default_rng(1).standard_normal(G)
    assert np.allclose(BaseWavelet(tau, familia, 3).suavizar(x), x, atol=1e-8)


def test_wavelet_truncacion_por_niveles():
    tau = grilla(48)
    b = BaseWavelet(tau, "haar", 3, K=6)
    assert b.cortes_ == [6, 12, 24, 48]
    assert list(np.unique(b.bloques_)) == ["V3"]
    x = np.repeat(np.arange(6.0), 8)                           # constante por bloques de 2^3
    assert np.allclose(b.suavizar(x), x, atol=1e-10)
    with pytest.raises(ValueError):
        BaseWavelet(tau, "haar", 3, K=7)
    with pytest.raises(ValueError):
        BaseWavelet(grilla(24), "haar", 4)
    K, tabla = elegir_K(np.atleast_2d(np.sin(2 * np.pi * tau)),
                        lambda K: BaseWavelet(tau, "la8", 3, K=K), range(1, 48))
    assert set(tabla) == {6, 12, 24}


@pytest.mark.parametrize("familia", ["haar", "d4", "la8"])
def test_wavelet_localidad_detalle_fino(familia):
    b = BaseWavelet(grilla(48), familia, 3)
    L = filtro(familia)[0].size
    for j in np.flatnonzero(b.bloques_ == "W1"):
        nz = np.flatnonzero(np.abs(b.Phi[:, j]) > 1e-12)
        largo = min(np.ptp(nz), np.ptp((nz + 24) % 48)) + 1   # soporte circular
        assert largo <= L


# --- tramos ---

@pytest.mark.parametrize("G,L", [(24, 3), (24, 6), (288, 12), (288, 36)])
def test_tramos_igual_a_r_y_ortonormal(G, L):
    b = BaseTramos(grilla(G), L)
    assert np.allclose(b.Phi, leer(f"tramos_G{G}_L{L}.csv"), atol=1e-12, rtol=0)
    assert np.allclose(b.gram_, np.eye(G // L), atol=1e-12)


def test_tramos_reconstruccion_y_localidad():
    tau = grilla(24)
    b = BaseTramos(tau, 6)
    x = np.repeat([1.0, -2.0, 0.5, 3.0], 6)
    assert np.allclose(b.suavizar(x), x)
    y = np.random.default_rng(2).standard_normal(24)
    s = b.suavizar(y)
    w = b.w
    assert np.isclose(s[0, 0], (w[:6] @ y[:6]) / w[:6].sum())     # media ponderada del bloque
    assert np.allclose(b.soportes_[1], [tau[6], tau[11]])
    assert np.all((b.Phi != 0).sum(axis=0) == 6)
    with pytest.raises(ValueError):
        BaseTramos(tau, 5)
