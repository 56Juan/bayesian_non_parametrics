import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import solve_triangular

from model_times_series_fd.fit.metricas import picp
from model_times_series_fd.models.garch_funcional import (
    BASES, EWMAFuncional, FGARCH11, VarianzaConstante, autofunciones_cuadrados, ljung_box,
    qlike_f)
from model_times_series_fd.models.garch_funcional.recursion import (
    desempacar, empacar, mco_y_gradiente, qml_y_gradiente)
from model_times_series_fd.utils.quadrature import Dominio

TAU = np.linspace(0, 1, 49)


def exogena(T, seed=5):
    """Curva positiva persistente, tipo volumen."""
    rng = np.random.default_rng(seed)
    a = np.zeros(T)
    for t in range(1, T):
        a[t] = 0.9 * a[t - 1] + 0.4 * rng.standard_normal()
    return np.exp(a)[:, None] * (1 + 0.5 * np.sin(np.pi * TAU)) * np.exp(
        0.2 * rng.standard_normal((T, TAU.size)))


def simular(modelo, d, A, B, T, C=None, Z=None, seed=0):
    rng = np.random.default_rng(seed)
    Phi, Gm, w = modelo.Phi, modelo.gram_, modelo.w
    M = len(d)
    C = np.zeros((M, M)) if C is None else C
    Zx = np.zeros((T + 300, M)) if Z is None else (Z * w) @ Phi
    s = np.linalg.solve(np.eye(M) - (A + B) @ Gm, d + C @ Zx.mean(0))
    Y = np.empty((T + 300, TAU.size))
    for t in range(T + 300):
        Y[t] = np.sqrt(Phi @ s) * rng.standard_normal(TAU.size)
        u = (Y[t] ** 2 * w) @ Phi
        s = d + A @ u + B @ (Gm @ s) + C @ Zx[t]
    return Y[300:]


D = np.array([0.3, 0.5, 0.8])
A = np.array([[0.15, 0.05, 0.0], [0.05, 0.2, 0.05], [0.0, 0.05, 0.25]])
B = 0.6 * np.eye(3) + 0.05


@pytest.fixture(scope="module")
def caso():
    m = FGARCH11.con_bsplines(TAU, 3, grado=2)
    return m, simular(m, D, A, B, 3000)


@pytest.fixture(scope="module")
def caso_x():
    m = FGARCH11.con_bsplines(TAU, 3, grado=2)
    Z = exogena(3300)
    C = np.diag([0.4, 0.3, 0.5])
    Y = simular(m, 0.3 * D, 0.5 * A, 0.6 * B, 3000, C=C, Z=Z)
    return Y, Z[300:]


def _grad_numerico(th, *args, f=qml_y_gradiente):
    num = np.empty_like(th)
    for i in range(th.size):
        e = np.zeros_like(th); e[i] = 1e-6
        num[i] = (f(th + e, *args)[0] - f(th - e, *args)[0]) / 2e-6
    return num


def _args_mco(m, Y, Z=None):
    """Argumentos de `mco_y_gradiente` (sin theta ni inicio) para el modelo m y las curvas Y."""
    U = m.proyectar_cuadrados(Y)
    L = np.linalg.cholesky(m.gram_)
    Uo = solve_triangular(L, U.T, lower=True).T
    Zx = np.zeros_like(U) if Z is None else (Z * m.w) @ m.Phi
    return L, m.gram_, U, Uo, Zx, U.mean(0), Zx.mean(0), Z is not None


def test_gradiente_exacto(caso):
    m, Y = caso
    U = m.proyectar_cuadrados(Y[:300])
    th = empacar(D, A, B)
    args = (m.gram_, U, np.zeros_like(U), U.mean(0), np.zeros(3), False)
    assert np.allclose(qml_y_gradiente(th, *args)[1], _grad_numerico(th, *args), rtol=1e-4, atol=1e-7)


def test_gradiente_exacto_con_exogena(caso_x):
    Y, Z = caso_x
    m = FGARCH11.con_bsplines(TAU, 3, grado=2, exogena=True)
    U, Zx = m.proyectar_cuadrados(Y[:300]), (Z[:300] * m.w) @ m.Phi
    th = empacar(D, A, B, 0.1 * np.ones((3, 3)))
    args = (m.gram_, U, Zx, U.mean(0), Zx.mean(0), True)
    assert m.n_parametros() == th.size
    assert np.allclose(qml_y_gradiente(th, *args)[1], _grad_numerico(th, *args), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("inicio", ["cero", "intercepto", "media"])
def test_gradiente_mco_exacto(caso, inicio):
    m, Y = caso
    th = empacar(D, A, B)
    args = _args_mco(m, Y[:300])
    f, g = mco_y_gradiente(th, *args, inicio)
    assert np.isfinite(f)
    assert np.allclose(g, _grad_numerico(th, *args, inicio, f=mco_y_gradiente), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("inicio", ["cero", "intercepto", "media"])
def test_gradiente_mco_exacto_con_exogena(caso_x, inicio):
    Y, Z = caso_x
    m = FGARCH11.con_bsplines(TAU, 3, grado=2, exogena=True)
    th = empacar(D, A, B, 0.1 * np.ones((3, 3)))
    args = _args_mco(m, Y[:300], Z[:300])
    g = mco_y_gradiente(th, *args, inicio)[1]
    assert np.allclose(g, _grad_numerico(th, *args, inicio, f=mco_y_gradiente), rtol=1e-4, atol=1e-7)


def test_gradiente_mco_base_con_signos_y_no_ortonormal():
    Phi = np.c_[np.ones(TAU.size), np.cos(np.pi * TAU), TAU - 0.5]
    m = FGARCH11(TAU, Phi)
    Gi = np.linalg.inv(m.gram_)
    Y = np.random.default_rng(3).standard_normal((200, TAU.size)) * (1 + 0.5 * np.sin(np.pi * TAU))
    args = _args_mco(m, Y)
    th = empacar(0.2 * Gi @ args[2].mean(0), 0.1 * Gi, 0.5 * Gi)         # B Gram = 0.5 I
    for inicio in ("cero", "intercepto", "media"):
        f, g = mco_y_gradiente(th, *args, inicio)
        assert np.isfinite(f)
        assert np.allclose(g, _grad_numerico(th, *args, inicio, f=mco_y_gradiente), rtol=1e-4, atol=1e-7)


def test_criterio_mco_es_la_formula_del_paper():
    """Q = 1/(n-1) sum_{i>=2} ||u_i - s_i||^2, s_i = d + A u_{i-1} + B s_{i-1}, base ortonormal."""
    rng = np.random.default_rng(7)
    Y = rng.standard_normal((150, TAU.size)) * (1 + 0.5 * np.sin(np.pi * TAU))
    Phi, _ = autofunciones_cuadrados(Y, FGARCH11(TAU, np.ones((TAU.size, 1))).w)
    m = FGARCH11(TAU, Phi[:, :2])
    assert np.allclose(m.gram_, np.eye(2), atol=1e-12)
    U = m.proyectar_cuadrados(Y)
    d, A2, B2 = np.array([0.2, 0.1]), np.array([[0.2, 0.0], [0.1, 0.1]]), np.array([[0.5, 0.1], [0.0, 0.4]])
    th = empacar(d, A2, B2)
    for inicio, s0 in (("cero", np.zeros(2)), ("intercepto", np.linalg.solve(np.eye(2) - B2, d))):
        s, total = s0, 0.0
        for i in range(1, len(U)):
            s = d + A2 @ U[i - 1] + B2 @ s
            total += np.sum((U[i] - s) ** 2)
        f = mco_y_gradiente(th, *_args_mco(m, Y), inicio)[0]
        assert np.isclose(f, total / (len(U) - 1))


def test_empacar_desempacar_ida_y_vuelta():
    th = empacar(D, A, B, 2 * A)
    for x, y in zip(desempacar(th, 3, True), (D, A, B, 2 * A)):
        assert np.array_equal(x, y)
    assert np.array_equal(desempacar(empacar(D, A, B), 3, False)[3], np.zeros((3, 3)))


def test_recupera_varianza_y_positividad(caso):
    m, Y = caso
    m.ajustar(Y[:2500])
    assert m.persistencia() < 1
    assert np.all(m.A_ >= 0) and np.all(m.B_ >= 0) and np.all(m.d_ > 0)
    verdad = FGARCH11.con_bsplines(TAU, 3, grado=2)
    verdad.d_, verdad.A_, verdad.B_ = D, A, B
    verdad.C_, verdad.u0_, verdad.z0_ = np.zeros((3, 3)), m.u0_, np.zeros(3)
    s_est = m.pronostico_varianza(Y)[2500:-1]
    s_ver = verdad.pronostico_varianza(Y)[2500:-1]
    assert np.median(np.abs(s_est - s_ver) / s_ver) < 0.1
    const = VarianzaConstante(TAU).ajustar(Y[:2500])
    assert qlike_f(Y[2501:], s_est, TAU) < qlike_f(Y[2501:], const.pronostico_varianza(Y)[2500:-1], TAU)


def test_exogena_util_mejora(caso_x):
    Y, Z = caso_x
    base = FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:2500])
    con_x = FGARCH11.con_bsplines(TAU, 3, grado=2, exogena=True).ajustar(Y[:2500], Z[:2500])
    q0 = qlike_f(Y[2501:], base.pronostico_varianza(Y)[2500:-1], TAU)
    q1 = qlike_f(Y[2501:], con_x.pronostico_varianza(Y, Z=Z)[2500:-1], TAU)
    assert q1 < q0 - 0.01
    assert con_x.C_.sum() > 0 and np.all(con_x.C_ >= 0)
    assert np.all(con_x.pronostico_varianza(Y, 5, Z) > 0)


def test_exogena_irrelevante_no_estorba(caso):
    m, Y = caso
    Z = exogena(len(Y), seed=9)
    base = FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:2500])
    con_x = FGARCH11.con_bsplines(TAU, 3, grado=2, exogena=True).ajustar(Y[:2500], Z[:2500])
    q0 = qlike_f(Y[2501:], base.pronostico_varianza(Y)[2500:-1], TAU)
    q1 = qlike_f(Y[2501:], con_x.pronostico_varianza(Y, Z=Z)[2500:-1], TAU)
    assert abs(q1 - q0) < 0.01
    with pytest.raises(ValueError):
        con_x.pronostico_varianza(Y)


def test_horizontes_y_bandas(caso):
    m, Y = caso
    m.ajustar(Y[:2500])
    S1, S50 = m.pronostico_varianza(Y, 1), m.pronostico_varianza(Y, 50)
    v_inf = np.linalg.solve(np.eye(3) - (m.A_ + m.B_) @ m.gram_, m.d_) @ m.Phi.T
    assert np.std(S50, axis=0).mean() < np.std(S1, axis=0).mean()
    assert np.allclose(S50.mean(0), v_inf, rtol=0.2)
    _, li, ls = m.intervalos(Y, nivel=0.9)
    assert abs(picp(Y[2500:], li[2499:-1], ls[2499:-1]) - 0.9) < 0.03


def test_forma_escalar_y_ewma(caso):
    _, Y = caso
    esc = FGARCH11.forma_escalar(TAU, Y[:2500]).ajustar(Y[:2500])
    assert esc.M == 1 and esc.persistencia() < 1
    ew = EWMAFuncional(TAU).ajustar(Y[:2500])
    assert ew.pronostico_varianza(Y).shape == Y.shape


def test_base_con_signos_solo_con_minimos_cuadrados():
    Phi = np.c_[np.ones(TAU.size), np.cos(np.pi * TAU)]
    m = FGARCH11(TAU, Phi)                                # MCO sin cotas
    assert not m.positividad and m.M == 2
    for kw in ({"estimador": "qml"}, {"positividad": True}, {"exogena": True}):
        with pytest.raises(ValueError):
            FGARCH11(TAU, Phi, **kw)
    with pytest.raises(ValueError):
        FGARCH11.con_bsplines(TAU, 3, exogena=True, intercepto="media")
    with pytest.raises(ValueError):
        FGARCH11(TAU, Phi, estimador="otro")
    with pytest.raises(ValueError):
        FGARCH11(TAU, Phi, inicio="otro")
    with pytest.raises(ValueError):
        FGARCH11.con_base(TAU, "otra", 3)
    with pytest.raises(ValueError):
        FGARCH11.con_base(TAU, "fpca", 3)                 # falta Y_ent
    assert set(BASES) == {"bspline", "fourier", "fpca"}


def test_mco_no_depende_de_la_base_dentro_del_mismo_span(caso):
    """Q y el pronostico son los mismos al cambiar de base dentro del span (Gram = L L')."""
    _, Y = caso
    Y = Y[:1000]
    m1 = FGARCH11.con_bsplines(TAU, 3, grado=2, positividad=False)
    R = np.linalg.inv(np.linalg.cholesky(m1.gram_)).T
    m2 = FGARCH11(TAU, m1.Phi @ R)                        # misma base, ortonormalizada
    assert np.allclose(m2.gram_, np.eye(3), atol=1e-10)
    m2.ajustar(Y)
    # alpha = Phi2 A2 Phi2' = Phi1 (R A2 R') Phi1', delta = Phi2 d2 = Phi1 (R d2)
    m1.d_, m1.A_, m1.B_, m1.C_ = R @ m2.d_, R @ m2.A_ @ R.T, R @ m2.B_ @ R.T, m2.C_
    m1.u0_, m1.z0_, m1.piso_ = m1.proyectar_cuadrados(Y).mean(0), m2.z0_, m2.piso_
    q = [mco_y_gradiente(empacar(m.d_, m.A_, m.B_), *_args_mco(m, Y), "intercepto")[0] for m in (m1, m2)]
    assert np.isclose(q[0], q[1], rtol=1e-9) and np.isclose(q[1], m2.objetivo_, rtol=1e-6)
    assert np.isclose(m1.persistencia(), m2.persistencia())
    assert np.allclose(m1.pronostico_varianza(Y), m2.pronostico_varianza(Y), rtol=1e-8)


def test_inicios_dan_varianzas_parecidas(caso):
    """Los tres arranques difieren en el pasado no observado: la varianza ajustada casi no cambia."""
    _, Y = caso
    S = {i: FGARCH11.con_bsplines(TAU, 3, grado=2, inicio=i).ajustar(Y[:2500]).pronostico_varianza(Y)[2500:-1]
         for i in ("cero", "intercepto", "media")}
    for i in ("cero", "media"):
        assert np.median(np.abs(S[i] - S["intercepto"]) / S["intercepto"]) < 0.1


def test_qml_sigue_disponible_y_concuerda_con_mco(caso):
    _, Y = caso
    q = FGARCH11.con_bsplines(TAU, 3, grado=2, estimador="qml").ajustar(Y[:2500])
    l = FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:2500])
    assert q.estimador == "qml" and l.estimador == "mco"
    assert q.qml_ is not None and q.objetivo_ == q.qml_ and l.qml_ is None
    sq, sl = q.pronostico_varianza(Y)[2500:-1], l.pronostico_varianza(Y)[2500:-1]
    assert np.median(np.abs(sq - sl) / sl) < 0.15


def _paper_41(n, rng, G=285, burn=400):
    """DGP de la sec. 4.1: delta = 0.01, alpha = beta = 12 t(1-t)s(1-s), eps con Cov = 2^{-200|t-s|}."""
    tau = np.arange(1, G + 1) / G
    dom = Dominio(tau)
    KW = 12 * np.outer(tau * (1 - tau), tau * (1 - tau)) * dom.w
    rho = 2.0 ** (-200.0 / G)
    z = rng.standard_normal((n + burn, G))
    eps = np.empty_like(z)
    eps[:, 0] = z[:, 0]
    for j in range(1, G):
        eps[:, j] = rho * eps[:, j - 1] + np.sqrt(1 - rho**2) * z[:, j]
    Y, s2 = np.empty_like(z), np.full(G, 0.01)
    for i in range(n + burn):
        Y[i] = np.sqrt(s2) * eps[i]
        s2 = 0.01 + KW @ (Y[i] ** 2 + s2)
    return dom, np.sqrt(30) * tau * (1 - tau), Y[burn:]


def test_mco_reproduce_la_tabla_41_del_paper():
    """Aue-Horvath-Pellatt (2017), Tabla 4.1, n = 600: d1 ~ .011, a11 ~ .412, b11 ~ .344 (verdad .0091, .4, .4)."""
    rng = np.random.default_rng(2024)
    est = []
    for _ in range(10):
        dom, phi1, Y = _paper_41(600, rng)
        m = FGARCH11(dom, phi1[:, None]).ajustar(Y)
        est.append([m.d_[0], m.A_[0, 0], m.B_[0, 0]])
    d1, a11, b11 = np.mean(est, axis=0)
    assert abs(d1 - np.sqrt(30) / 600) < 0.003
    assert abs(a11 - 0.4) < 0.06
    assert 0.25 < b11 < 0.45


def test_base_fpca_son_las_autofunciones_de_D_n(caso):
    _, Y = caso
    Y_ent = Y[:1500]
    m = FGARCH11.con_fpca(TAU, Y_ent, varianza=0.9, max_componentes=3)
    assert np.allclose(m.gram_, np.eye(m.M), atol=1e-10)
    lam, acum = m.lam_fpca_, m.varianza_fpca_
    assert np.all(np.diff(lam) <= 1e-15) and np.isclose(acum[-1], 1.0)
    k = int(np.searchsorted(acum, 0.9 - 1e-12)) + 1
    assert m.M == min(k, 3)
    Q = Y_ent**2 - (Y_ent**2).mean(0)                      # D_n(t, s) = (1/n) sum (y^2 - ybar2)(t)(y^2 - ybar2)(s)
    Dn = Q.T @ Q / len(Q)
    Phi = FGARCH11.con_fpca(TAU, Y_ent, M=3).Phi
    for j in range(3):
        assert np.allclose((Dn * m.w) @ Phi[:, j], lam[j] * Phi[:, j], atol=1e-10)
    assert FGARCH11.con_fpca(TAU, Y_ent, M=2).M == 2
    with pytest.raises(ValueError):
        FGARCH11.con_fpca(TAU, Y_ent, M=0)
    assert m.intercepto == "media" and not m.positividad   # con signos, delta~ por defecto


@pytest.mark.parametrize("base", ["fpca", "bspline"])
def test_intercepto_media_ancla_la_media_de_largo_plazo(caso, base):
    _, Y = caso
    Y_ent = Y[:1500]
    m = FGARCH11.con_base(TAU, base, 3, Y_ent, intercepto="media").ajustar(Y_ent)
    assert m.persistencia() < 1
    largo = m.Phi @ np.linalg.solve(np.eye(3) - (m.A_ + m.B_) @ m.gram_, m.d_) + m.delta_fuera_
    assert np.allclose(largo, np.mean(Y_ent**2, axis=0), rtol=1e-8)
    assert np.allclose(m.omega(), m.Phi @ m.d_ + m.delta_fuera_)


def test_exponente_de_lyapunov_separa_estacionario_de_explosivo(caso):
    _, Y = caso
    m = FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:2500])
    hs, prod = m.exponente_lyapunov("hs"), m.exponente_lyapunov("producto")
    assert hs < 0 and prod < 0 and prod <= hs + 1e-9        # el producto nunca supera a la norma HS
    assert m.exponente_lyapunov() == hs
    m.A_, m.B_ = 8 * m.A_, 8 * m.B_
    assert m.exponente_lyapunov("hs") > 0 and m.exponente_lyapunov("producto") > 0
    with pytest.raises(ValueError):
        m.exponente_lyapunov("otro")


def test_lyapunov_producto_es_el_exponente_del_modelo_escalar(caso):
    """Con M = 1 (gemela escalar) gamma_t es un numero: a e2_t + b; el exponente es E log |a e2 + b|."""
    _, Y = caso
    m = FGARCH11.forma_escalar(TAU, Y[:2000]).ajustar(Y[:2000])
    a, b = m.A_[0, 0] * (m.Phi[:, 0] ** 2 * m.w).sum(), m.B_[0, 0] * m.gram_[0, 0]
    e2 = m.E_ent_**2
    # gamma_t c = A Phi'W(e2 * Phi c) + B G c, con Phi c = c Phi: el factor es A sum(w e2 Phi^2) + B G
    g = m.A_[0, 0] * (e2 * m.Phi[:, 0] ** 2 * m.w).sum(axis=1) + b
    esperado = np.mean(np.log(np.abs(g)))
    assert np.isclose(m.exponente_lyapunov("producto"), esperado, atol=0.02)
    assert a > 0


def test_aviso_si_el_operador_aleatorio_no_es_contractivo(caso, monkeypatch):
    from model_times_series_fd.models.garch_funcional import fgarch as modulo
    _, Y = caso
    with warnings.catch_warnings():                          # un ajuste sano no avisa
        warnings.simplefilter("error")
        FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:1500])
    real = modulo.estimar_mco

    def explosivo(gram, *a, **k):                            # B Gram con radio espectral 1.05
        r = real(gram, *a, **k)
        r["B"] = r["B"] * (1.05 / np.max(np.abs(np.linalg.eigvals(r["B"] @ gram))))
        return r

    monkeypatch.setattr(modulo, "estimar_mco", explosivo)
    with pytest.warns(UserWarning, match="Lyapunov"):
        FGARCH11.con_bsplines(TAU, 3, grado=2).ajustar(Y[:1500])


def test_base_con_signos_deja_la_varianza_positiva():
    rng = np.random.default_rng(11)
    Y = rng.standard_normal((400, TAU.size)) * (0.5 + np.sin(np.pi * TAU)) * np.exp(
        0.4 * rng.standard_normal((400, 1)))
    m = FGARCH11.con_fpca(TAU, Y, M=3, intercepto="mco").ajustar(Y)
    for h in (1, 5):
        S2 = m.pronostico_varianza(Y, h)
        assert np.all(np.isfinite(S2)) and np.all(S2 >= m.piso_)
    assert np.all(m.varianza_en_muestra(Y) >= m.piso_) and 0.0 <= m.frac_piso_ <= 1.0


def test_ljung_box_ruido():
    x = np.random.default_rng(1).standard_normal(2000)
    assert ljung_box(x, 10)[1] > 0.01


def test_pipeline_far_fgarch():
    import pandas as pd
    from model_times_series_fd.fit.metricas import METRICAS_A, METRICAS_B
    from model_times_series_fd.pipelines.fgarch import evaluar_far_fgarch
    rng = np.random.default_rng(0)
    tau = np.linspace(0, 1, 16)
    Y = np.cumsum(rng.standard_normal((300, 16)), 1) * 0.1
    u = pd.date_range("2020-01-01", periods=300, freq="D", tz="UTC")
    r = evaluar_far_fgarch(Y, u, tau, "2020-09-01", candidatos=(4,))
    tab = r["tabla"]
    assert len(tab) == 3 * 4 * 2 and r["n_prueba"] == 300 - r["n_ent"]
    assert set(METRICAS_A + METRICAS_B) <= set(tab.columns)
    # Bloque A depende solo de la media
    assert tab.groupby("media")["rmse_f"].nunique().eq(1).all()


def test_pipeline_elegir_M_dos_criterios(caso):
    from model_times_series_fd.pipelines.fgarch import elegir_M
    _, Y = caso
    Y_ent = Y[:1500]
    M, tabla = elegir_M(Y_ent, TAU, (2, 3, 4, 5), criterio="varianza", varianza=0.9, base="fpca")
    acum = np.array([tabla[k] for k in sorted(tabla)])
    assert np.all(np.diff(acum) >= 0) and M == min(int(np.searchsorted(acum, 0.9 - 1e-12)) + 1, 5)
    M2, tabla2 = elegir_M(Y_ent, TAU, (2, 3, 4), base="fpca")           # prediccion (QLIKE)
    assert M2 in (2, 3, 4) and M2 == min(tabla2, key=tabla2.get)
    M3, _ = elegir_M(Y_ent, TAU, (3, 4), base="bspline")
    assert M3 in (3, 4)
    with pytest.raises(ValueError):
        elegir_M(Y_ent, TAU, (3,), criterio="varianza", base="bspline")
    with pytest.raises(ValueError):
        elegir_M(Y_ent, TAU, (3,), criterio="otro")


@pytest.mark.parametrize("base", ["bspline", "fpca"])
def test_pipeline_evaluar_fgarch_con_cada_base(caso, base):
    from model_times_series_fd.pipelines.fgarch import evaluar_fgarch
    _, Y = caso
    Y = Y[:1000]
    u = pd.date_range("2020-01-01", periods=len(Y), freq="D", tz="UTC")
    r = evaluar_fgarch(Y, u, TAU, u[800], horizontes=(1,), candidatos=(2, 3), base=base)
    nombre = [n for n in r["modelos"] if n.startswith("fgarch")][0]
    assert r["base"] == base and r["modelos"][nombre].M == r["M"]
    dg = r["diag"][nombre]
    assert dg["convergio"] and np.isfinite(dg["lyapunov"]) and 0.0 <= dg["frac_piso"] <= 1.0
    if base == "bspline":                                 # con FPCA sobre ruido rugoso D_n es casi plana
        assert dg["lyapunov"] < 0
    assert np.isfinite(r["tabla"].qlike).all()


def test_elegir_M_fourier_por_defecto(caso):
    from model_times_series_fd.pipelines.fgarch import CANDIDATOS_M, elegir_M
    _, Y = caso
    M, tabla = elegir_M(Y[:600], TAU, base="fourier")
    assert set(tabla) <= set(CANDIDATOS_M["fourier"]) and M % 2 == 1
