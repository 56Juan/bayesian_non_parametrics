"""Recursion del FGARCH(1,1)-X en coordenadas y sus criterios con gradiente exacto.

    s_t = d + A u_{t-1} + B v_{t-1} + C z_{t-1},   v_t = Gram s_t,

con u_t = <y_t^2, phi> y v_t = <sigma_t^2, phi>. Dos criterios:
  mco  Aue, Horvath y Pellatt (2017, sec. 3): suma de ||u_t - v_t||^2 en coordenadas
       ortonormales (con Gram = I es exactamente el del paper), recursion truncada que
       suma desde t = 2 (ver `inicio` en `mco_y_gradiente`).
  qml  (1/T) sum_t sum_j (u_tj / v_tj + log v_tj); extension, exige base no negativa.

Funciones puras sobre arreglos: no saben de curvas ni de bases.
theta = [d, vec(A), vec(B), vec(C)?] (C solo si hay exogena).

Funciones
---------
- `desempacar(theta, M, exogena)`: separa el vector de parámetros en d, A, B y C.
- `empacar(d, A, B, ...)`: apila d, A, B y C en un solo vector; es la inversa de `desempacar`.
- `filtrar(d, A, B, C, gram, U, Zx, u0, z0)`: recorre la recursión de la varianza condicional, a un
  paso.
- `qml_y_gradiente(theta, gram, U, Zx, u0, z0, exogena)`: calcula el criterio de
  cuasi-verosimilitud y su gradiente.
- `mco_y_gradiente(theta, L, gram, U, Uo, Zx, u0, z0, exogena, ...)`: calcula el criterio de
  mínimos cuadrados del paper y su gradiente.
"""

from __future__ import annotations

import numpy as np

__all__ = ["desempacar", "empacar", "filtrar", "qml_y_gradiente", "mco_y_gradiente"]


def desempacar(theta, M: int, exogena: bool):
    """Separa el vector de parámetros en d, A, B y C.

    Parámetros
    ----------
    theta : np.ndarray
        Parámetros apilados [d, vec(A), vec(B), vec(C)?].
    M : int
        Número de funciones de la base.
    exogena : bool
        True si theta incluye la matriz C.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (d (M,), A, B, C (M, M)); C es cero si no hay exógena.

    Restricciones
    -------------
    - El largo de theta debe ser M + 2M², o M + 3M² con exógena.
    - d, A y B (y C con exógena) son vistas de theta: modificarlas la modifica.
    """
    k = M * M
    d, A, B = theta[:M], theta[M:M + k].reshape(M, M), theta[M + k:M + 2 * k].reshape(M, M)
    C = theta[M + 2 * k:].reshape(M, M) if exogena else np.zeros((M, M))
    return d, A, B, C


def empacar(d, A, B, C=None) -> np.ndarray:
    """Apila d, A, B y C en un solo vector; es la inversa de `desempacar`.

    Parámetros
    ----------
    d : np.ndarray (M,)
        Intercepto.
    A : np.ndarray (M, M)
        Coeficientes de y².
    B : np.ndarray (M, M)
        Coeficientes de la varianza rezagada.
    C : np.ndarray (M, M) o None, por defecto None
        Coeficientes de la exógena; None si no hay.

    Devuelve
    --------
    np.ndarray
        theta = [d, vec(A), vec(B), vec(C)?].

    Restricciones
    -------------
    - No valida que las dimensiones sean consistentes.
    """
    partes = [d, np.ravel(A), np.ravel(B)]
    if C is not None:
        partes.append(np.ravel(C))
    return np.concatenate(partes)


def filtrar(d, A, B, C, gram, U, Zx, u0, z0):
    """Recursión de la varianza condicional en coordenadas, a un paso.

    El arranque usa u0 como u_{-1} y v_{-1}.

    Parámetros
    ----------
    d : np.ndarray (M,)
        Intercepto.
    A : np.ndarray (M, M)
        Coeficientes de y².
    B : np.ndarray (M, M)
        Coeficientes de la varianza rezagada.
    C : np.ndarray (M, M)
        Coeficientes de la exógena (ceros si no hay).
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    U : np.ndarray (n, M)
        Proyecciones u_t = <y_t², φ>, una fila por día.
    Zx : np.ndarray (n, M)
        Proyecciones de la exógena; ceros si no hay.
    u0 : np.ndarray (M,)
        Valor de arranque de u y v.
    z0 : np.ndarray (M,)
        Valor de arranque de la exógena.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (S, V), ambos (n, M): fila t = s_{t|t-1} y v_{t|t-1}.

    Restricciones
    -------------
    - La fila t usa sólo U y Zx hasta t - 1.
    - Si el modelo no es estable la recursión diverge; no se controla.
    """
    T, M = U.shape
    S, V = np.empty((T, M)), np.empty((T, M))
    u_prev, v_prev, z_prev = u0, u0, z0
    for t in range(T):
        s = d + A @ u_prev + B @ v_prev + C @ z_prev
        S[t], V[t] = s, gram @ s
        u_prev, v_prev, z_prev = U[t], V[t], Zx[t]
    return S, V


def _filtro_lineal(c, Phi):
    """Resuelve s_t = c_t + Phi s_{t-1} (s_{-1} = 0) para las filas de c, por doblado.

    Después del paso con desfase k, s_t suma las 2k potencias más recientes de Phi, así que bastan
    log2(n) productos matriciales vectorizados en vez de un bucle de n pasos.

    Parámetros
    ----------
    c : np.ndarray (n, M)
        Término independiente, una fila por paso.
    Phi : np.ndarray (M, M)
        Matriz de transición.

    Devuelve
    --------
    np.ndarray (n, M)
        Los estados s_t; `c` no se modifica.

    Restricciones
    -------------
    - Con radio espectral de Phi > 1 las potencias pueden desbordar; quien llama lo revisa.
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
    """Criterio de cuasi-verosimilitud y su gradiente, por recursión hacia atrás.

    Parámetros
    ----------
    theta : np.ndarray
        Parámetros apilados [d, vec(A), vec(B), vec(C)?].
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    U : np.ndarray (n, M)
        Proyecciones u_t = <y_t², φ>, una fila por día.
    Zx : np.ndarray (n, M)
        Proyecciones de la exógena; ceros si no hay.
    u0 : np.ndarray (M,)
        Valor de arranque de u y v.
    z0 : np.ndarray (M,)
        Valor de arranque de la exógena.
    exogena : bool
        True si theta incluye la matriz C.

    Devuelve
    --------
    tuple[float, np.ndarray]
        (QML, dQML/dtheta); (inf, ceros) si alguna v_{tj} no es positiva.

    Restricciones
    -------------
    - Requiere una base no negativa, para que las proyecciones de la varianza sean positivas.
    - Trabaja sobre arreglos ya proyectados: no valida formas ni valores.
    """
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
    """Criterio de mínimos cuadrados de Aue-Horváth-Pellatt (2017) y su gradiente.

    Q = (1/N) Σ_t ||Uo_t - L' s_t||², con gram = L L', Uo = U L^{-T} (proyecciones en la base
    ortonormalizada) y L' s_t = <sigma_t², φ> en esas mismas coordenadas.

    El paper trunca la suma (3.4) a lo observado y suma desde t = 2; `inicio` fija cómo se trata el
    pasado no observado (sólo cambia el arranque s_1):

      "cero"        s_1 = 0: se trunca también la suma del intercepto (fórmula impresa).
      "intercepto"  s_1 = (I - B Gram)^{-1} (d + C z0): la suma del intercepto es infinita
                    (no necesita datos) y sólo se trunca la de y². Reproduce la Tabla 4.1.
      "media"       la fila 0 parte de u0 (como el filtro) y suma desde t = 1.

    Parámetros
    ----------
    theta : np.ndarray
        Parámetros apilados [d, vec(A), vec(B), vec(C)?].
    L : np.ndarray (M, M)
        Factor de Cholesky inferior de `gram`.
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    U : np.ndarray (n, M)
        Proyecciones u_t = <y_t², φ>, una fila por día.
    Uo : np.ndarray (n, M)
        Proyecciones en la base ortonormalizada, U L^{-T}.
    Zx : np.ndarray (n, M)
        Proyecciones de la exógena; ceros si no hay.
    u0 : np.ndarray (M,)
        Valor de arranque de u y v.
    z0 : np.ndarray (M,)
        Valor de arranque de la exógena.
    exogena : bool
        True si theta incluye la matriz C.
    inicio : {"intercepto", "cero", "media"}, por defecto 'intercepto'
        Tratamiento del pasado no observado.

    Devuelve
    --------
    tuple[float, np.ndarray]
        (Q, dQ/dtheta); (inf, ceros) si la recursión no es finita o, con "intercepto", si el radio
        espectral de B Gram es >= 1.

    Restricciones
    -------------
    - Un `inicio` desconocido se trata como "media"; lo valida `FGARCH11`.
    - Trabaja sobre arreglos ya proyectados: no valida formas ni valores.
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
