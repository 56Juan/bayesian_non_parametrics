"""Recursion del FGARCH(1,1)-X en coordenadas y sus criterios con gradiente exacto.

    s_t = d + A u_{t-1} + B v_{t-1} + C z_{t-1},   v_t = Gram s_t,

con u_t = <y_t^2, phi> y v_t = <sigma_t^2, phi>. Dos criterios:
  mco  Aue, Horvath y Pellatt (2017, sec. 3): suma de ||u_t - v_t||^2 en coordenadas
       ortonormales (con Gram = I es exactamente el del paper), recursion truncada que
       suma desde t = 2 (ver `inicio` en `mco_y_gradiente`).
  qml  (1/T) sum_t sum_j (u_tj / v_tj + log v_tj); extension, exige base no negativa.

Funciones puras sobre arreglos: no saben de curvas ni de bases.
theta = [d, vec(A), vec(B), vec(C)?] (C solo si hay exogena).
"""

from __future__ import annotations

import numpy as np

__all__ = ["desempacar", "empacar", "filtrar", "qml_y_gradiente", "mco_y_gradiente"]


def desempacar(theta, M: int, exogena: bool):
    k = M * M
    d, A, B = theta[:M], theta[M:M + k].reshape(M, M), theta[M + k:M + 2 * k].reshape(M, M)
    C = theta[M + 2 * k:].reshape(M, M) if exogena else np.zeros((M, M))
    return d, A, B, C


def empacar(d, A, B, C=None) -> np.ndarray:
    partes = [d, np.ravel(A), np.ravel(B)]
    if C is not None:
        partes.append(np.ravel(C))
    return np.concatenate(partes)


def filtrar(d, A, B, C, gram, U, Zx, u0, z0):
    """(S, V): fila t = s_{t|t-1} y v_{t|t-1}; el arranque usa u0 como u_{-1} y v_{-1}."""
    T, M = U.shape
    S, V = np.empty((T, M)), np.empty((T, M))
    u_prev, v_prev, z_prev = u0, u0, z0
    for t in range(T):
        s = d + A @ u_prev + B @ v_prev + C @ z_prev
        S[t], V[t] = s, gram @ s
        u_prev, v_prev, z_prev = U[t], V[t], Zx[t]
    return S, V


def _filtro_lineal(c, Phi):
    """s_t = c_t + Phi s_{t-1} (s_{-1} = 0) para las filas de c, por doblado.

    Despues del paso con desfase k, s_t suma las 2k potencias mas recientes de Phi, asi que
    bastan log2(n) productos matriciales vectorizados en vez de un bucle de n pasos.
    """
    s = c.copy()
    P, k, n = Phi, 1, len(c)
    while k < n:
        s[k:] += s[:-k] @ P.T
        k *= 2
        if k < n:
            P = P @ P
    return s


def qml_y_gradiente(theta, gram, U, Zx, u0, z0, exogena: bool):
    """(QML, dQML/dtheta), con el gradiente por recursion hacia atras."""
    M = U.shape[1]
    d, A, B, C = desempacar(theta, M, exogena)
    S, V = filtrar(d, A, B, C, gram, U, Zx, u0, z0)
    if np.any(V <= 0):
        return np.inf, np.zeros_like(theta)
    T = U.shape[0]
    f = float(np.sum(U / V + np.log(V)) / T)
    g = (1.0 / V - U / V**2) / T                         # df/dV_t
    BG = B @ gram
    Lam = np.empty_like(S)                               # df/ds_t total
    lam = np.zeros(M)
    for t in range(T - 1, -1, -1):
        lam = gram @ g[t] + BG.T @ lam
        Lam[t] = lam
    partes = [Lam.sum(0), (Lam.T @ np.vstack([u0, U[:-1]])).ravel(),
              (Lam.T @ np.vstack([u0, V[:-1]])).ravel()]
    if exogena:
        partes.append((Lam.T @ np.vstack([z0, Zx[:-1]])).ravel())
    return f, np.concatenate(partes)


def mco_y_gradiente(theta, L, gram, U, Uo, Zx, u0, z0, exogena: bool, inicio: str = "intercepto"):
    """(Q, dQ/dtheta) del criterio de minimos cuadrados de Aue-Horvath-Pellatt (2017).

    Q = (1/N) sum_t ||Uo_t - L' s_t||^2 con gram = L L', Uo = U L^{-T} (proyecciones
    en la base ortonormalizada) y L' s_t = <sigma_t^2, phi> en esas mismas coordenadas.

    El paper trunca la suma (3.4) a lo observado y suma desde t = 2; `inicio` fija como se
    trata el pasado no observado (solo cambia el arranque s_1):
      "cero"        s_1 = 0: se trunca tambien la suma del intercepto (formula impresa).
      "intercepto"  s_1 = (I - B Gram)^{-1} (d + C z0): la suma del intercepto es infinita
                    (no necesita datos) y solo se trunca la de y^2. Reproduce la Tabla 4.1.
      "media"       la fila 0 parte de u0 (como el filtro) y suma desde t = 1.
    """
    n, M = U.shape
    d, A, B, C = desempacar(theta, M, exogena)
    BG = B @ gram
    t0 = 1
    if inicio == "cero":
        s0 = np.zeros(M)
    elif inicio == "intercepto":
        if np.max(np.abs(np.linalg.eigvals(BG))) >= 1.0:
            return np.inf, np.zeros_like(theta)
        s0 = np.linalg.solve(np.eye(M) - BG, d + C @ z0)
    else:
        s0 = d + (A + B) @ u0 + C @ z0
        t0 = 0
    c = np.empty((n, M))                                 # s_t = c_t + (B Gram) s_{t-1}
    c[0] = s0
    c[1:] = d + U[:-1] @ A.T + Zx[:-1] @ C.T
    with np.errstate(all="ignore"):
        S = _filtro_lineal(c, BG)
    if not np.all(np.isfinite(S)):
        return np.inf, np.zeros_like(theta)
    V = S @ gram                                         # gram simetrica: v_t = Gram s_t
    R = Uo[t0:] - S[t0:] @ L                             # fila: (Uo_t - L' s_t)'
    N = R.shape[0]
    f = float(np.sum(R**2) / N)
    g = np.zeros((n, M))
    g[t0:] = (-2.0 / N) * (R @ L.T)                      # dQ/ds_t directo
    Lam = _filtro_lineal(g[::-1], BG.T)[::-1]            # dQ/ds_t total: Lam_t = g_t + BG' Lam_{t+1}
    dd, dA, dB = Lam[1:].sum(0), Lam[1:].T @ U[:-1], Lam[1:].T @ V[:-1]
    dC = Lam[1:].T @ Zx[:-1]
    if inicio == "media":
        dd = dd + Lam[0]
        dA = dA + np.outer(Lam[0], u0)
        dB = dB + np.outer(Lam[0], u0)
        dC = dC + np.outer(Lam[0], z0)
    elif inicio == "intercepto":                         # S_0 = (I - BG)^{-1} (d + C z0)
        mu = np.linalg.solve((np.eye(M) - BG).T, Lam[0])
        dd = dd + mu
        dB = dB + np.outer(mu, V[0])
        dC = dC + np.outer(mu, z0)
    partes = [dd, dA.ravel(), dB.ravel()] + ([dC.ravel()] if exogena else [])
    return f, np.concatenate(partes)
