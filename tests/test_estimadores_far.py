"""Bosq, Kargin-Onatski y CCA funcional sobre un FAR controlado.

rho = diag(0, 0.9, 0.95) en tres senos L2-ortonormales, con varianzas de innovacion
(10, 1, 0.05): la direccion 1 tiene mucha varianza y no predice, la 2 es la que mas baja el
ECM y la 3 tiene la correlacion mas alta con varianza minima. Se suma ruido blanco chico,
isotropo en L2, para que Gamma sea invertible en la grilla.
"""

import numpy as np
import pytest

from model_times_series_fd.fit.metricas import rmse_f
from model_times_series_fd.models.far.comun import ModeloFAR, lista_rezagos
from model_times_series_fd.models.far.far_bosq import FARBosq
from model_times_series_fd.models.far.far_cca import (FARCanonico, penalizacion_curvatura,
                                                      seleccionar_canonico)
from model_times_series_fd.models.far.far_ko import FactoresPredictivos, seleccionar_factores
from model_times_series_fd.utils.quadrature import Dominio, pesos_normalizados

G = 30
TAU = np.linspace(0, 1, G)
W = pesos_normalizados(TAU)
RAIZ_W = np.sqrt(W)
RHO = np.array([0.0, 0.9, 0.95])
S2 = np.array([10.0, 1.0, 0.05])                      # varianzas de innovacion
RUIDO = 1e-3                                           # varianza del ruido por direccion L2


def _base():
    C = np.stack([np.sin(j * np.pi * TAU) for j in (1, 2, 3)], axis=1) * RAIZ_W[:, None]
    Q, _ = np.linalg.qr(C)
    return (Q / RAIZ_W[:, None]).T                     # (3, G), ortonormales en L2


E = _base()


def simular(n, seed=0, ruido=RUIDO):
    rng = np.random.default_rng(seed)
    xi = np.empty((n, 3))
    xi[0] = rng.standard_normal(3) * np.sqrt(S2 / (1 - RHO**2))
    eps = rng.standard_normal((n, 3)) * np.sqrt(S2)
    for t in range(1, n):
        xi[t] = RHO * xi[t - 1] + eps[t]
    blanco = rng.standard_normal((n, G)) * np.sqrt(ruido) / RAIZ_W
    return 0.5 + TAU + xi @ E + blanco, xi


def _momentos(X):
    Z = (X - X.mean(axis=0)) * RAIZ_W
    return Z.T @ Z / Z.shape[0], Z[1:].T @ Z[:-1] / (Z.shape[0] - 1)


def _coseno(f, g):
    return abs(np.sum(f * g * W)) / np.sqrt(np.sum(f**2 * W) * np.sum(g**2 * W))


def _corr_factor(m, X, xi):
    """|corr| del primer factor <X_t - mu, b_1> con cada score verdadero."""
    f = ((X - m.mu_) * W) @ m.pesos_[0]
    return np.array([abs(np.corrcoef(f, xi[:, j])[0, 1]) for j in range(3)])


@pytest.fixture(scope="module")
def datos():
    X, xi = simular(25000)
    return X[:20000], X[20000:], xi[:20000]


@pytest.fixture(scope="module")
def k1(datos):
    ent = datos[0]
    return {"bosq": FARBosq(TAU, 1, 1).ajustar(ent),
            "ko": FactoresPredictivos(TAU, 1, 1e-3).ajustar(ent),
            "cca": FARCanonico(TAU, 1, 1e-4).ajustar(ent)}


# ---------- el ejemplo controlado ----------
def test_con_k1_cada_metodo_elige_su_direccion(datos, k1):
    ent, _, xi = datos
    for nombre, j in (("bosq", 0), ("ko", 1), ("cca", 2)):
        c = _corr_factor(k1[nombre], ent, xi)
        assert c.argmax() == j and c[j] > 0.99, (nombre, c)
    assert _coseno(k1["bosq"].pesos_[0], E[0]) > 0.99     # autofuncion de mayor varianza
    assert _coseno(k1["ko"].cargas_[0], E[1]) > 0.99      # carga en la direccion que predice
    assert k1["cca"].importancia_[0] == pytest.approx(0.95**2, abs=0.03)


def test_ecm_con_k1_ordenado_ko_cca_bosq(datos, k1):
    ent, prueba, _ = datos
    obs = prueba[1:]
    ecm = {n: rmse_f(obs, m.predecir(prueba[:-1]), TAU) ** 2 for n, m in k1.items()}
    media = rmse_f(obs, np.broadcast_to(ent.mean(axis=0), obs.shape), TAU) ** 2
    assert ecm["ko"] < ecm["cca"] < ecm["bosq"]
    assert ecm["bosq"] == pytest.approx(media, rel=5e-3)  # la direccion 1 no predice


def test_ko_cada_factor_baja_el_ecm_en_sigma2(datos):
    """Teorema 2 de Kargin y Onatski: con alpha = 0, pasar de k - 1 a k factores baja el ECM
    de un paso en la muestra en sigma_k^2."""
    ent = datos[0]
    centradas = ent - ent.mean(axis=0)
    ecm = [np.mean(centradas[1:] ** 2 @ W)]               # k = 0: pronosticar la media
    for k in (1, 2, 3):
        ko = FactoresPredictivos(TAU, k, 0.0, escala_alpha="absoluta").ajustar(ent)
        ecm.append(np.mean(ko.residuos(ent) ** 2 @ W))
    assert np.allclose(-np.diff(ecm), ko.importancia_[:3], rtol=1e-3)


@pytest.mark.parametrize("cero", [0.0, 1e-10])
def test_k_completo_los_tres_nucleos_son_yule_walker(datos, cero):
    ent = datos[0][:5000]
    gamma, F = _momentos(ent)
    psi = np.linalg.solve(gamma, F.T).T / np.outer(RAIZ_W, RAIZ_W)      # F Gamma^{-1}
    modelos = {"bosq": FARBosq(TAU, 1, G),
               "ko": FactoresPredictivos(TAU, G, cero, escala_alpha="absoluta"),
               "cca": FARCanonico(TAU, G, cero)}
    for nombre, m in modelos.items():
        err = np.linalg.norm(m.ajustar(ent).nucleo() - psi) / np.linalg.norm(psi)
        assert err < 1e-6, (nombre, err)


# ---------- cada estimador es su formula ----------
def test_ko_es_la_formula_del_paper(datos):
    ent, alpha = datos[0][:3000], 0.7
    ko = FactoresPredictivos(TAU, 3, alpha, escala_alpha="absoluta").ajustar(ent)
    gamma, F = _momentos(ent)
    gamma_a = gamma + alpha * np.eye(G)
    e, U = np.linalg.eigh(gamma_a)
    R = (U / np.sqrt(e)) @ U.T
    sigma2 = np.linalg.eigvalsh(R @ F.T @ F @ R)[::-1]
    B, A = (ko.pesos_ * RAIZ_W).T, (ko.cargas_ * RAIZ_W).T             # en coordenadas
    assert np.allclose(ko.importancia_, sigma2[:ko.importancia_.size])
    assert np.allclose(B.T @ gamma_a @ B, np.eye(3), atol=1e-10)       # b_j Gamma_a-ortonormales
    assert np.allclose(A, F @ B)                                       # a_j = F b_j
    assert ko.proporcion_explicada() == pytest.approx(sigma2[:3].sum() / sigma2.sum())
    assert ko.varianza_explicada() == ko.proporcion_explicada()


def test_cca_resuelve_el_problema_generalizado(datos):
    ent, lam = datos[0][:3000], 1e-9
    cca = FARCanonico(TAU, 3, lam, escala_suavidad="absoluta").ajustar(ent)
    gamma, F = _momentos(ent)
    gamma_l = gamma + lam * cca.P_
    B, A = (cca.pesos_ * RAIZ_W).T, (cca.cargas_ * RAIZ_W).T
    r2 = cca.importancia_[:3]
    assert np.allclose(F.T @ np.linalg.solve(gamma_l, F @ B), gamma_l @ B * r2, rtol=1e-6, atol=1e-9)
    assert np.allclose(B.T @ gamma_l @ B, np.eye(3), atol=1e-8)        # Gamma_l-ortonormales
    assert np.allclose(A, F @ B @ np.linalg.inv(B.T @ gamma @ B))      # regresion general
    assert np.all((r2 > 0) & (r2 < 1)) and np.all(np.diff(cca.importancia_) <= 1e-12)


@pytest.mark.parametrize("tau", [TAU, np.sort(np.r_[0.0, 1.0, np.random.default_rng(1).uniform(size=25)])])
def test_penalizacion_es_la_integral_de_la_segunda_derivada(tau):
    dom = Dominio(tau)
    P, raiz = penalizacion_curvatura(dom), np.sqrt(dom.w)
    lineal, cuadratica = (2 - 3 * tau) * raiz, tau**2 * raiz                # b'' = 0 y b'' = 2
    assert abs(lineal @ P @ lineal) < 1e-6 * (cuadratica @ P @ cuadratica)
    assert cuadratica @ P @ cuadratica == pytest.approx(4 * dom.w[1:-1].sum(), rel=1e-6)


# ---------- compatibilidad ----------
def _rrr_anterior(X, k, alpha, rezagos, h=1):
    """Copia de la aritmetica de FactoresPredictivos antes del cambio de estimador."""
    Z = (X - X.mean(axis=0)) * RAIZ_W
    L = lista_rezagos(rezagos)
    origenes = np.arange(max(L) - 1, Z.shape[0] - h)
    D = np.hstack([Z[origenes + 1 - i] for i in L])
    Y = Z[origenes + h]
    DtD = D.T @ D
    lam = alpha * np.trace(DtD) / DtD.shape[0]
    B = np.linalg.solve(DtD + lam * np.eye(DtD.shape[0]), D.T @ Y)
    _, s, Vt = np.linalg.svd(D @ B, full_matrices=False)
    Vk = Vt[:min(k, Vt.shape[0])].T
    return B @ Vk @ Vk.T, s, Vk.T / RAIZ_W


@pytest.mark.parametrize("k, alpha, rezagos", [(1, 1e-3, 1), (2, 1.0, 2), (3, 500.0, [1, 3])])
def test_rrr_ridge_reproduce_el_estimador_anterior(datos, k, alpha, rezagos):
    ent, prueba = datos[0][:3000], datos[1][:200]
    ko = FactoresPredictivos(TAU, k, alpha, rezagos, estimador="rrr_ridge").ajustar(ent)
    B, s, direcciones = _rrr_anterior(ent, k, alpha, rezagos)
    assert np.array_equal(ko.B_, B)
    assert np.array_equal(ko.direcciones_, direcciones)
    assert ko.varianza_explicada() == pytest.approx(np.sum(s[:k] ** 2) / np.sum(s**2), rel=1e-12)


def test_llamadas_anteriores_siguen_funcionando(datos):
    ent = datos[0][:1000]
    ko = FactoresPredictivos(TAU, 2, 1e-2)
    assert ko.estimador == "kargin_onatski" and ko.escala_alpha == "traza"
    ko.ajustar(ent)
    assert ko.direcciones_.shape == (2, G)
    assert np.allclose(np.sum(ko.direcciones_**2 * W, axis=1), 1.0)


# ---------- interfaz comun ----------
CONSTRUCTORES = {
    "bosq": lambda r=1: FARBosq(TAU, 1, 3),
    "farp": lambda r=1: FARBosq(TAU, r, 3),
    "ko": lambda r=1: FactoresPredictivos(TAU, 3, 1e-2, r),
    "cca": lambda r=1: FARCanonico(TAU, 3, 1e-2, r),
}


@pytest.mark.parametrize("nombre", list(CONSTRUCTORES))
def test_interfaz_comun(datos, nombre):
    ent = datos[0][:3000]
    m = CONSTRUCTORES[nombre]().ajustar(ent)
    assert isinstance(m, ModeloFAR)
    k = m.d_
    assert m.pesos_.shape == (k, G) and m.cargas_.shape == (k, G)
    assert np.all(np.diff(m.importancia_) <= 1e-12)          # de mayor a menor
    assert 0 < m.proporcion_explicada() <= 1
    psi = m.nucleo()
    assert np.allclose(psi, m.cargas_.T @ m.pesos_)       # psi = sum_j a_j (x) b_j
    X = ent[:50]                                           # (Psi f)(tau) = int psi(tau, s) f(s) ds
    assert np.allclose(m.predecir(X) - m.mu_, (X - m.mu_) @ (psi * W).T)
    assert m.radio_espectral() < 1


@pytest.mark.parametrize("nombre", ["farp", "ko", "cca"])
def test_nucleo_por_rezago(datos, nombre):
    ent = datos[0][:3000]
    m = CONSTRUCTORES[nombre]([1, 3]).ajustar(ent)
    X, n = ent[:60], 60
    esperado = m.mu_ + sum((X[m.m - i:n + 1 - i] - m.mu_) @ (m.nucleo(i) * W).T for i in (1, 3))
    assert np.allclose(m.predecir(X), esperado)
    assert np.allclose(m.nucleo(3), m.cargas_.T @ m.pesos_[:, G:])
    with pytest.raises(ValueError):
        m.nucleo(2)


@pytest.mark.parametrize("nombre", list(CONSTRUCTORES))
def test_sin_look_ahead(datos, nombre):
    """Ajustado con X[:n0], nada depende de X[n0:]: ni lo estimado ni los pronosticos
    (ni sus bandas) desde origenes anteriores a n0."""
    X, n0 = datos[0][:800], 500
    Y = X.copy()
    Y[n0:] = 3.0 * Y[n0:] + 5.0
    r = 1 if nombre == "bosq" else [1, 2]
    m1, m2 = CONSTRUCTORES[nombre](r).ajustar(X[:n0]), CONSTRUCTORES[nombre](r).ajustar(Y[:n0])
    psi = m1.nucleo()
    assert np.array_equal(psi, m2.nucleo())
    filas = n0 - m1.m + 1
    for h in (1, 3):
        bx, by = m1.intervalos(X, h), m1.intervalos(Y, h)
        for u, v in zip(bx, by):
            assert np.array_equal(u[:filas], v[:filas])
    assert np.array_equal(m1.nucleo(), psi)               # predecir no toca lo ajustado


@pytest.mark.parametrize("rezagos", [1, [1, 2]])
@pytest.mark.parametrize("clase", [FactoresPredictivos, FARCanonico])
def test_k_sobre_el_rango_de_las_curvas_se_recorta(clase, rezagos):
    """Curvas de rango 3 (sin ruido, como tras suavizar en una base chica): k = 10 da el
    mismo modelo que k = 3, sin direcciones fuera de los datos que inflen el radio espectral."""
    X = simular(1500, ruido=0.0)[0]
    ent, prueba = X[:1200], X[1200:]
    m3, m10 = clase(TAU, 3, 1e-6, rezagos).ajustar(ent), clase(TAU, 10, 1e-6, rezagos).ajustar(ent)
    assert m10.d_ == 3 and m10.pesos_.shape[0] == 3
    assert np.array_equal(m10.predecir(prueba, 5), m3.predecir(prueba, 5))
    assert m10.radio_espectral() == pytest.approx(0.95, abs=0.02)


# ---------- seleccion y validaciones ----------
def test_selectores_por_validacion_hacia_adelante(datos):
    ent = datos[0][:1500]
    hp, sel = seleccionar_factores(ent, TAU, ks=(1, 2), alphas=(1e-3, 1e-1), pliegues=2, h_val=2)
    tab = sel.errores
    assert len(tab) == 4 and (hp["k"], hp["alpha"]) == min(tab, key=tab.get) and hp["k"] == 2
    assert sel.d == 2 and sel.validacion == {"frac_val": 0.2, "pliegues": 2, "h_val": 2}
    ko = FactoresPredictivos(TAU, **hp).ajustar(ent, sel)
    assert ko.d_ == 2 and ko.seleccion_ is sel and ko.resumen()["rmse_val"] == tab[(2, hp["alpha"])]
    hc, sc = seleccionar_canonico(ent, TAU, ks=(1, 2), suavidades=(1e-4, 1.0), pliegues=2)
    tc = sc.errores
    assert len(tc) == 4 and (hc["k"], hc["suavidad"]) == min(tc, key=tc.get) and hc["k"] == 2
    assert FARCanonico(TAU, **hc).ajustar(ent, sc).d_ == 2
    assert list(sc.tabla().columns) == ["k", "suavidad", "rmse_val"] and len(sc.tabla()) == 4


def test_validaciones():
    with pytest.raises(ValueError):
        FactoresPredictivos(TAU, 1, estimador="otro")
    with pytest.raises(ValueError):
        FactoresPredictivos(TAU, 1, escala_alpha="otra")
    with pytest.raises(ValueError):
        FARCanonico(TAU, 1, -1.0)
    with pytest.raises(ValueError):
        FARCanonico(TAU, 0)
    with pytest.raises(ValueError):
        FARCanonico(TAU, 1, escala_suavidad="otra")
    with pytest.raises(RuntimeError):
        FARCanonico(TAU).nucleo()
    with pytest.raises(RuntimeError):
        FARBosq(TAU, 1, 1).nucleo()


def test_los_selectores_dan_lo_mismo_que_ajustar_cada_candidato():
    X = np.random.default_rng(5).normal(size=(120, 3)) @ E + 1
    X[1:] += 0.6 * (X[:-1] - 1)
    dom = Dominio(TAU)
    for f, clase, pen in ((seleccionar_factores, FactoresPredictivos, (1e-3, 0.1)),
                          (seleccionar_canonico, FARCanonico, (1e-2, 1.0))):
        _, sel = f(X, dom, (1, 2, 3), pen, 2, pliegues=2)
        for (k, a), error in sel.errores.items():
            p = [clase(dom, k, a, 2).ajustar(X[:i]).predecir(X[i - 2:j - 1], 1)
                 for i, j in ((96, 108), (108, 120))]
            assert np.isclose(error, rmse_f(X[96:], np.vstack(p), dom))
