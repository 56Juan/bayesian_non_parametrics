import numpy as np
import pytest

from model_times_series_fd.fit.metricas import (
    METRICAS_A, METRICAS_B, evaluar, mpiw, picp, picp_simultaneo, rmse_f)
from model_times_series_fd.models.far.comun import bloques_de_validacion, validar_por_prediccion
from model_times_series_fd.models.far.far_bosq import (
    FARBosq, ajustar_bosq, componentes_por_varianza)

TAU = np.linspace(0, 1, 101)
K = 4
A_VERDAD = np.array([[0.6, 0.2, 0.0, 0.0],
                     [0.1, 0.4, 0.15, 0.0],
                     [0.0, 0.1, 0.3, 0.1],
                     [0.0, 0.0, 0.1, 0.2]])
SIGMA = np.array([1.0, 0.7, 0.5, 0.3])
BASE = np.sqrt(2) * np.cos(np.pi * np.outer(np.arange(1, K + 1), TAU))   # (K, G)
MU = np.sin(2 * np.pi * TAU) + 1.0


def simular(T, seed=0, ruido=0.05):
    rng = np.random.default_rng(seed)
    xi = np.zeros((T + 200, K))
    for t in range(1, T + 200):
        xi[t] = A_VERDAD @ xi[t - 1] + SIGMA * rng.standard_normal(K)
    xi = xi[200:]
    X = MU + xi @ BASE + ruido * rng.standard_normal((T, TAU.size))
    return X, xi


@pytest.fixture(scope="module")
def datos():
    X, xi = simular(3000)
    return X[:2400], X[2400:], xi[2400:]


def test_autofunciones_ortonormales(datos):
    m = FARBosq(TAU, 1, 4).ajustar(datos[0])
    G = (m.autofunciones_ * m.w) @ m.autofunciones_.T
    assert np.allclose(G, np.eye(4), atol=1e-10)


def test_media_es_la_de_entrenamiento(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, 4).ajustar(ent)
    A0, mu0 = m.A_[1].copy(), m.mu_.copy()
    m.predecir(prueba)
    assert np.array_equal(m.mu_, ent.mean(axis=0))
    assert np.array_equal(m.A_[1], A0) and np.array_equal(m.mu_, mu0)


def test_reconstruccion_mejora_con_p(datos):
    errs = [FARBosq(TAU, 1, p).ajustar(datos[0]).error_reconstruccion(datos[1])
            for p in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(errs, errs[1:]))


def test_recupera_el_predictor_oraculo(datos):
    ent, prueba, xi = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    pred = m.predecir(prueba[:-1])
    oraculo = MU + (xi[:-1] @ A_VERDAD.T) @ BASE
    sobre = rmse_f(prueba[1:], pred, TAU)
    optimo = rmse_f(prueba[1:], oraculo, TAU)
    assert sobre <= 1.05 * optimo
    assert abs(m.radio_espectral() - np.max(np.abs(np.linalg.eigvals(A_VERDAD)))) < 0.05


def test_gana_a_la_media_y_a_la_persistencia(datos):
    ent, prueba, _ = datos
    pred = FARBosq(TAU, 1, K).ajustar(ent).predecir(prueba[:-1])
    obs = prueba[1:]
    assert rmse_f(obs, pred, TAU) < rmse_f(obs, np.tile(ent.mean(0), (len(obs), 1)), TAU)
    assert rmse_f(obs, pred, TAU) < rmse_f(obs, prueba[:-1], TAU)


def test_yule_walker_con_un_rezago_y_mco_con_varios(datos):
    m = FARBosq(TAU, 1, K).ajustar(datos[0])
    B, *_ = np.linalg.lstsq(m.scores_[:-1], m.scores_[1:], rcond=None)
    assert m.estimador_ == "yule_walker" and np.allclose(m.A_[1], B.T, atol=0.02)
    assert FARBosq(TAU, [1, 2], K).estimador_ == "mco"
    assert FARBosq(TAU, 2, K).ajustar(datos[0]).A_.keys() == {1, 2}


def test_iterado_aplica_el_operador_sobre_el_pronostico(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    uno = m.predecir(prueba)
    assert np.allclose(m.predecir(prueba, 2), m.predecir(uno))           # t+2 desde el de t+1
    A = m.A_[1]
    assert np.allclose(m.predecir_scores(prueba, 3), m.proyectar(prueba) @ (A @ A @ A).T)


def test_residuos_sin_estructura(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    e = m.residuos(prueba)
    xi = m.proyectar(e + m.mu_)
    r1 = [np.corrcoef(xi[1:, k], xi[:-1, k])[0, 1] for k in range(K)]
    assert np.max(np.abs(r1)) < 0.15


def test_intervalos_puntuales_cubren_cerca_del_nominal(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    pred, li, ls = m.intervalos(prueba[:-1], nivel=0.95)
    assert np.all(ls >= li) and np.allclose(pred, m.predecir(prueba[:-1]))
    assert 0.93 <= picp(prueba[1:], li, ls) <= 0.97


def test_intervalos_simultaneos_cubren_la_curva(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    _, li, ls = m.intervalos(prueba[:-1], nivel=0.90, tipo="simultaneo")
    _, lp, up = m.intervalos(prueba[:-1], nivel=0.90, tipo="puntual")
    assert picp_simultaneo(prueba[1:], li, ls) >= 0.85
    assert picp_simultaneo(prueba[1:], li, ls) > picp_simultaneo(prueba[1:], lp, up)


def test_intervalos_mas_anchos_con_mayor_nivel_y_evaluar(datos):
    ent, prueba, _ = datos
    m = FARBosq(TAU, 1, K).ajustar(ent)
    p, l80, u80 = m.intervalos(prueba[:-1], nivel=0.80)
    _, l99, u99 = m.intervalos(prueba[:-1], nivel=0.99)
    assert mpiw(l99, u99, TAU) > mpiw(l80, u80, TAU)
    r = evaluar(prueba[1:], p, TAU, l80, u80, nivel=0.80)
    assert set(r) == set(METRICAS_A + METRICAS_B)
    with pytest.raises(ValueError):
        m.intervalos(prueba, tipo="otro")


def test_seleccion_de_d_evita_componentes_de_ruido():
    X, _ = simular(1500, seed=3)
    m = FARBosq(TAU, 1, "prediccion", max_componentes=8).ajustar(X)
    errores = m.seleccion_.errores
    assert 3 <= m.d_ <= 4
    assert errores[8] > errores[m.d_]


def test_estimador_de_bosq_es_pi_D_Cinv(datos):
    """rho = pi^k D_n C_n^{-1} (C_n truncada a k autofunciones), armado en la grilla sin la clase."""
    ent, prueba, _ = datos
    k = 3
    m = FARBosq(TAU, 1, k).ajustar(ent)
    raiz_w, n = np.sqrt(m.w), len(ent)
    Z = (ent - ent.mean(0)) * raiz_w                     # L2(w) -> R^G
    C = Z.T @ Z / n
    D = Z[1:].T @ Z[:-1] / (n - 1)                       # D_n x = (1/(n-1)) sum <X_i - mu, x>(X_{i+1} - mu)
    lam, V = np.linalg.eigh(C)
    lam, V = lam[::-1][:k], V[:, ::-1][:, :k]
    rho = V @ (V.T @ D @ V) @ np.diag(1 / lam) @ V.T     # pi^k D C~^{-1}
    esperado = ent.mean(0) + ((prueba - ent.mean(0)) * raiz_w @ rho.T) / raiz_w
    assert np.allclose(m.autovalores_[:m.d_], lam) and np.allclose(m.importancia_, m.autovalores_)
    assert np.allclose(m.predecir(prueba), esperado)


def test_modo_varianza_explicada(datos):
    ent, _, _ = datos
    m = FARBosq(TAU, 1, 0.95).ajustar(ent)
    Z = (ent - ent.mean(0)) * np.sqrt(m.w)
    lam = np.linalg.eigvalsh(Z.T @ Z / len(ent))[::-1]
    acum = np.cumsum(lam) / lam.sum()
    assert m.d_ == int(np.searchsorted(acum, 0.95)) + 1
    assert acum[m.d_ - 1] >= 0.95 > acum[m.d_ - 2]
    assert m.proporcion_explicada() >= 0.95 - 1e-9
    assert m.seleccion_.criterio == "varianza" and list(m.seleccion_.errores) == [m.d_]
    assert FARBosq(TAU, 1, 0.5).ajustar(ent).d_ < m.d_
    assert FARBosq(TAU, 1, 0.999, max_componentes=2).ajustar(ent).d_ == 2
    assert FARBosq(TAU).componentes == "prediccion"      # el modo por defecto


def test_modo_prediccion_coincide_con_validar_por_prediccion():
    X, _ = simular(1500, seed=3)
    m = ajustar_bosq(X, TAU, 1, "prediccion", max_componentes=8)
    d, errores = validar_por_prediccion(X, TAU, lambda c: FARBosq(TAU, 1, c), range(1, 9))
    assert m.d_ == d and 3 <= m.d_ <= 4
    s = m.seleccion_
    assert s.errores == errores and s.criterio == "prediccion" and s.candidatos == list(range(1, 9))
    assert s.d == m.d_ == min(errores, key=errores.get) and s.rmse_val == errores[d]
    # el modelo final se reajusta con todo el entrenamiento, con el d elegido
    assert np.allclose(m.A_[1], FARBosq(TAU, 1, d).ajustar(X).A_[1])


def test_modo_prediccion_con_horizonte_y_pliegues():
    X, _ = simular(1200, seed=4)
    m = FARBosq(TAU, 1, "prediccion", max_componentes=6, h_val=2, pliegues=3).ajustar(X)
    assert m.seleccion_.validacion == {"frac_val": 0.2, "pliegues": 3, "h_val": 2}
    assert set(m.seleccion_.errores) <= set(range(1, 7)) and 2 <= m.d_ <= 5


def test_validacion_hacia_adelante_no_mira_el_futuro():
    X, _ = simular(300)
    vistos, origenes = [], []

    class Espia:
        m = 1

        def __init__(self, c):
            self.c = c

        def ajustar(self, X):
            vistos.append(len(X))
            self.mu = X.mean(axis=0)
            return self

        def predecir(self, X, h=1):
            origenes.append(len(X))
            return np.tile(self.mu, (len(X), 1))

    validar_por_prediccion(X, TAU, Espia, [1, 2], frac_val=0.2, pliegues=2)
    assert vistos == [240, 270, 240, 270]                # ajusta solo con lo anterior a cada bloque
    assert origenes == [30, 30, 30, 30]                  # un origen por cada curva a pronosticar
    assert bloques_de_validacion(100, 0.2, 2) == [(80, 90), (90, 100)]


def test_validacion_desempata_por_el_primer_candidato():
    """Errores iguales salvo redondeo: gana el primero en el orden de los candidatos."""

    class Desfase:
        m = 1

        def __init__(self, d):
            self.d = d

        def ajustar(self, X):
            return self

        def predecir(self, X, h=1):
            return X + self.d

    X = np.ones((100, TAU.size))
    desfase = {1: 0.5, 2: 0.1 + 1e-13, 3: 0.1, 4: np.nan}
    mejor, errores = validar_por_prediccion(X, TAU, lambda c: Desfase(desfase[c]), list(desfase))
    assert mejor == 2 and errores[3] < errores[2] and np.isnan(errores[4])
    assert validar_por_prediccion(X, TAU, lambda c: Desfase(desfase[c]), [1, 2, 3], rtol=0)[0] == 3


def test_componentes_por_varianza_y_validaciones_de_modo():
    d, acum = componentes_por_varianza(np.sqrt([6.0, 3.0, 1.0]), 0.85)
    assert d == 2 and np.allclose(acum, [0.6, 0.9, 1.0])
    assert componentes_por_varianza(np.sqrt([6.0, 3.0, 1.0]), 0.85, max_componentes=1)[0] == 1
    for malo in ("otro", 0, 0.0, 1.5, True, None):
        with pytest.raises(ValueError):
            FARBosq(TAU, 1, malo)
    with pytest.raises(ValueError):
        bloques_de_validacion(100, frac_val=1.5)


def test_validaciones():
    X, _ = simular(50)
    with pytest.raises(ValueError):
        FARBosq(TAU, 1, 60).ajustar(X)
    with pytest.raises(ValueError):
        FARBosq(TAU, 1, 2, max_componentes=0)
    with pytest.raises(RuntimeError):
        FARBosq(TAU, 1, 2).predecir(X)


def test_d_no_supera_el_rango_numerico():
    X, _ = simular(400)
    P = BASE.T @ np.linalg.pinv(BASE.T)                     # proyección a rango K (= representar)
    Xr = MU + (X - MU) @ P.T
    m = FARBosq(TAU, 1, "prediccion", pliegues=3).ajustar(Xr)
    assert m.d_ <= K and m.condicion_ < 1e8 and m.radio_espectral() < 1
    assert max(m.seleccion_.errores) <= K
    with pytest.raises(ValueError):
        FARBosq(TAU, 1, K + 1).ajustar(Xr)
