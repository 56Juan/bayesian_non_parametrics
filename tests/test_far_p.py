import numpy as np
import pytest

from model_times_series_fd.fit.metricas import picp, rmse_f
from model_times_series_fd.models.far.comun import validar_por_prediccion
from model_times_series_fd.models.far.far_bosq import FARBosq

TAU = np.linspace(0, 1, 101)
K = 3
BASE = np.sqrt(2) * np.cos(np.pi * np.outer(np.arange(1, K + 1), TAU))
MU = np.sin(2 * np.pi * TAU) + 1.0
SIGMA = np.array([1.0, 0.7, 0.5])
A1 = np.array([[0.5, 0.1, 0.0], [0.0, 0.4, 0.1], [0.1, 0.0, 0.3]])
A2 = np.array([[0.25, 0.0, 0.05], [0.05, 0.2, 0.0], [0.0, 0.1, 0.15]])
A3 = np.array([[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]])


def simular(T, coef, seed=0, ruido=0.05):
    """VAR en scores con coef = {rezago: matriz}; curvas = MU + scores @ BASE + ruido."""
    rng = np.random.default_rng(seed)
    m, N = max(coef), T + 300
    xi = np.zeros((N, K))
    for t in range(m, N):
        xi[t] = sum(A @ xi[t - i] for i, A in coef.items()) + SIGMA * rng.standard_normal(K)
    xi = xi[300:]
    return MU + xi @ BASE + ruido * rng.standard_normal((T, TAU.size)), xi


def oraculo(xi, coef):
    """Pronostico verdadero un paso adelante, para los origenes m-1..n-2."""
    m, n = max(coef), xi.shape[0]
    ori = np.arange(m - 1, n - 1)
    return MU + sum(xi[ori + 1 - i] @ A.T for i, A in coef.items()) @ BASE


def partir(T, coef, seed=0, n_prueba=600):
    X, xi = simular(T, coef, seed)
    return X[:-n_prueba], X[-n_prueba:], xi[-n_prueba:]


COEF2 = {1: A1, 2: A2}
COEF13 = {1: A1, 3: A3}


@pytest.fixture(scope="module")
def far2():
    return partir(3000, COEF2)


@pytest.fixture(scope="module")
def far13():
    return partir(3000, COEF13, seed=1)


def test_procesos_de_prueba_son_estacionarios():
    for coef in (COEF2, COEF13):
        m = max(coef)
        C = np.zeros((K * m, K * m))
        for i, A in coef.items():
            C[:K, (i - 1) * K:i * K] = A
        C[K:, :-K] = np.eye(K * (m - 1))
        assert np.max(np.abs(np.linalg.eigvals(C))) < 0.95


def test_rezagos_en_lista_son_mco_a_mano(far2):
    ent, prueba, _ = far2
    m = FARBosq(TAU, [1, 3], 3).ajustar(ent)
    xi, ori = m.scores_, np.arange(2, len(ent) - 1)
    B, *_ = np.linalg.lstsq(np.hstack([xi[ori], xi[ori - 2]]), xi[ori + 1], rcond=None)
    assert m.estimador_ == "mco" and np.allclose(m.A_[1], B[:3].T) and np.allclose(m.A_[3], B[3:].T)
    assert np.allclose(m.predecir_scores(prueba), m.proyectar(m.predecir(prueba)))


def test_far2_recupera_el_oraculo_y_gana_a_rezago_uno(far2):
    ent, prueba, xi = far2
    m2 = FARBosq(TAU, 2, K).ajustar(ent)
    m1 = FARBosq(TAU, 1, K).ajustar(ent)
    obs = prueba[2:]
    r2 = rmse_f(obs, m2.predecir(prueba[:-1]), TAU)
    r1 = rmse_f(obs, m1.predecir(prueba[:-1])[1:], TAU)
    opt = rmse_f(obs, oraculo(xi, COEF2), TAU)
    assert r2 <= 1.05 * opt
    assert r2 < r1


def test_radio_espectral_cercano_al_verdadero(far2):
    ent, _, _ = far2
    C = np.zeros((2 * K, 2 * K))
    C[:K, :K], C[:K, K:], C[K:, :K] = A1, A2, np.eye(K)
    verdad = np.max(np.abs(np.linalg.eigvals(C)))
    assert abs(FARBosq(TAU, 2, K).ajustar(ent).radio_espectral() - verdad) < 0.05


def test_rezagos_como_lista(far13):
    ent, prueba, xi = far13
    m = FARBosq(TAU, [1, 3], K).ajustar(ent)
    m1 = FARBosq(TAU, 1, K).ajustar(ent)
    assert m.rezagos_ == [1, 3] and set(m.A_) == {1, 3}
    obs = prueba[3:]
    r = rmse_f(obs, m.predecir(prueba[:-1]), TAU)
    assert r <= 1.05 * rmse_f(obs, oraculo(xi, COEF13), TAU)
    assert r < rmse_f(obs, m1.predecir(prueba[:-1])[2:], TAU)


def test_proporcion_de_varianza_define_d(far2):
    ent, _, _ = far2
    m = FARBosq(TAU, 1, 0.99).ajustar(ent)
    Z = (ent - ent.mean(0)) * np.sqrt(m.w)
    acum = np.cumsum(np.linalg.svd(Z, compute_uv=False) ** 2)
    acum /= acum[-1]
    assert acum[m.d_ - 1] >= 0.99 > acum[m.d_ - 2]
    assert m.proporcion_explicada() >= 0.99 - 1e-9
    assert FARBosq(TAU, 1, 0.5).ajustar(ent).d_ < m.d_
    assert FARBosq(TAU, 2, 0.99, max_componentes=2).ajustar(ent).d_ == 2


def test_dos_modos_de_seleccion_de_d(far2):
    ent, _, _ = far2
    mv = FARBosq(TAU, 2, 0.9).ajustar(ent)
    mp = FARBosq(TAU, 2, "prediccion", max_componentes=6).ajustar(ent)
    assert mv.seleccion_.criterio == "varianza" and mv.proporcion_explicada() >= 0.9 - 1e-9
    err = mp.seleccion_.errores
    assert mp.seleccion_.criterio == "prediccion" and mp.seleccion_.d == mp.d_
    assert mp.d_ == min(err, key=err.get) and set(err) <= set(range(1, 7))
    # sobre la dimension verdadera el error queda plano (componentes de ruido): no se exige un d exacto
    assert mp.d_ >= K and err[K] <= 1.01 * err[mp.d_] and err[1] > 1.05 * err[K]
    with pytest.raises(ValueError):
        FARBosq(TAU, 1, "otro")


def test_causalidad_y_forma(far2):
    ent, prueba, _ = far2
    m = FARBosq(TAU, 2, K).ajustar(ent)
    p0 = m.predecir(prueba)
    assert p0.shape == (len(prueba) - 1, TAU.size)
    alterada = prueba.copy()
    alterada[100:] += 5.0
    p1 = m.predecir(alterada)
    assert np.allclose(p0[:99], p1[:99])         # el origen k usa solo X[:k+2]
    assert not np.allclose(p0[99:], p1[99:])


def test_directo_e_iterado(far2):
    ent, prueba, _ = far2
    m = FARBosq(TAU, 2, K).ajustar(ent)
    assert np.allclose(m.predecir(prueba, 1, "iterado"), m.predecir(prueba, 1, "directo"))
    obs = prueba[2 + 1:]
    it = rmse_f(obs, m.predecir(prueba, 2, "iterado")[:-2], TAU)
    di = rmse_f(obs, m.predecir(prueba, 2, "directo")[:-2], TAU)
    assert abs(it - di) / it < 0.02


def test_intervalos_far2(far2):
    ent, prueba, _ = far2
    m = FARBosq(TAU, 2, K).ajustar(ent)
    pred, li, ls = m.intervalos(prueba[:-1], nivel=0.95)
    assert np.all(ls >= li)
    assert 0.93 <= picp(prueba[2:], li, ls) <= 0.97


def test_seleccion_de_rezagos(far2):
    X = np.vstack(far2[:2])[:1500]
    (p, _), errores = validar_por_prediccion(
        X, TAU, lambda c: FARBosq(TAU, c[0], c[1]),
        [(p, v) for p in range(1, 5) for v in (0.95, 0.99)])
    assert p >= 2
    assert errores[(2, 0.99)] < errores[(1, 0.99)]


def test_validaciones(far2):
    ent = far2[0]
    with pytest.raises(ValueError):
        FARBosq(TAU, rezagos=0)
    with pytest.raises(ValueError):
        FARBosq(TAU, rezagos=[0, 2])
    with pytest.raises(ValueError):
        FARBosq(TAU, 1, 1.5)
    with pytest.raises(ValueError):
        FARBosq(TAU, 3, 30).ajustar(ent[:40])
    with pytest.raises(RuntimeError):
        FARBosq(TAU, 2).predecir(ent)
    with pytest.raises(ValueError):
        FARBosq(TAU, 2, K).ajustar(ent).predecir(ent[:1])
