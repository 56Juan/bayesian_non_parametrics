"""Estimación del SARMA multiplicativo de los scores por máxima verosimilitud condicional.

    Phi(B) Phi_s(B^s) w_t = Theta(B) Theta_s(B^s) e_t,     e_t ~ (0, Sigma)

con los polinomios expandidos (`polinomios`), A del AR y M del MA:

    e_t = w_t - sum_l A_l w_{t-l} + sum_l M_l e_{t-l}.

Se minimiza (1/2) log det(sum_t e_t e_t' / n), la verosimilitud gaussiana condicional sin sus
constantes; sin MA ni producto de factores es MCO. Las innovaciones anteriores al primer día con
historia (tantas como el mayor rezago del MA) no se fijan en cero: se estiman y su cuadrado entra
en la suma, como en la suma de cuadrados no condicional de Box y Jenkins. Con un MA casi no
invertible, partir de cero deja el pronóstico atado a los primeros días. En la práctica se
anteponen filas libres r_0 al lado derecho de la recursión (`_resolver`). Con operadores diagonales, log de la varianza
de cada score por separado: un SARIMA univariado por score. La recursión del MA es un sistema
triangular en banda, que se resuelve de una vez, y el gradiente sale del sistema traspuesto.

Los scores se tipifican antes de estimar y los operadores se devuelven en la escala original. El
punto inicial es el de Hannan y Rissanen (1982, Biometrika 69(1), 81-94): innovaciones de una
autorregresión larga y luego MCO.

Funciones
---------
- `innovaciones(w, A, M, ...)`: innovaciones de una secuencia, con su arranque estimado.
- `estimar(w, orden, estacional, diagonal)`: estima los cuatro grupos de operadores.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.lapack import dtbtrs
from scipy.optimize import minimize

from .polinomios import expandir, gradiente_factores, radio

__all__ = ["innovaciones", "estimar"]

_GRANDE = 1e10


def _banda(M: dict, n: int, k: int) -> np.ndarray:
    """I - sum_l M_l B^l sobre n días, en el formato de banda inferior de LAPACK.

    Parámetros
    ----------
    M : dict[int, np.ndarray (k, k)]
        Matrices del MA expandido.
    n, k : int
        Días y scores.

    Devuelve
    --------
    np.ndarray ((L + 1) k, n k)
        ab[i - j, j] = T[i, j], con L el mayor rezago.

    Restricciones
    -------------
    - M no vacío.
    """
    ab = np.zeros(((max(M) + 1) * k, n * k))
    ab[0] = 1.0
    for l, A in M.items():
        for a in range(k):
            for b in range(k):
                ab[l * k + a - b, b::k] -= A[a, b]
    return ab


def _resolver(ab, r, traspuesta: bool = False) -> np.ndarray:
    """Resuelve T x = r (o T' x = r) con T triangular en banda.

    Parámetros
    ----------
    ab : np.ndarray o None
        La de `_banda`; None es la identidad.
    r : np.ndarray (n, k)
        Lado derecho.
    traspuesta : bool, por defecto False
        True resuelve con T'.

    Devuelve
    --------
    np.ndarray (n, k)
        La solución; puede desbordar si el MA no es invertible.

    Restricciones
    -------------
    - Filas en orden temporal.
    """
    if ab is None:
        return r
    x, _ = dtbtrs(ab, r.reshape(-1, 1), uplo="L", trans="T" if traspuesta else "N", diag="U")
    return x.reshape(r.shape)


def innovaciones(w, A: dict, M: dict, sigma=None, m: int | None = None) -> np.ndarray:
    """Innovaciones e_t de una secuencia de scores.

    Parámetros
    ----------
    w : np.ndarray (n, k)
        Scores en orden temporal.
    A, M : dict[int, np.ndarray (k, k)]
        AR y MA expandidos.
    sigma : np.ndarray (k, k) o None, por defecto None
        Covarianza de las innovaciones, que pondera el arranque; None parte de cero.
    m : int o None, por defecto None
        Días de w con que se estima el arranque; None los usa todos.

    Devuelve
    --------
    np.ndarray (n - L, k)
        Desde el día L = max(A), el primero con historia.

    Restricciones
    -------------
    - n > L. Causal desde el día m: e_t usa w hasta max(t, m - 1).
    """
    L, (n, k) = max(A, default=0), w.shape
    r = w[L:] - sum((w[L - l:n - l] @ C.T for l, C in A.items()), 0)
    if not M:
        return r
    q = max(M)
    e = _resolver(_banda(M, q + r.shape[0], k), np.vstack([np.zeros((q, k)), r]))
    if sigma is None:
        return e[q:]
    # e es lineal en r_0: mínimos cuadrados ponderados con los primeros días
    filas = q + min(r.shape[0], (n if m is None else m) - L)
    P = np.linalg.inv(np.linalg.cholesky(sigma))
    H, _ = dtbtrs(_banda(M, q + r.shape[0], k), np.eye((q + r.shape[0]) * k, q * k), uplo="L",
                  diag="U")
    blanco = lambda Y: np.einsum("ab,tbc->tac", P, Y.reshape(-1, k, Y.shape[-1])).reshape(Y.shape)
    r0 = np.linalg.lstsq(blanco(H[:filas * k]), -blanco(e[:filas].reshape(-1, 1)), rcond=None)[0]
    return e[q:] + (H @ r0).reshape(e.shape)[q:]


def _objetivo(e, diagonal: bool):
    """(1/2) log det de la covarianza de e y su gradiente.

    Parámetros
    ----------
    e : np.ndarray (n, k)
        Innovaciones.
    diagonal : bool
        True usa sólo las varianzas.

    Devuelve
    --------
    tuple[float, np.ndarray (n, k)]
        Valor y derivada respecto de e.

    Restricciones
    -------------
    - LinAlgError si la covarianza es singular.
    """
    n = e.shape[0]
    if diagonal:
        v = np.mean(e**2, axis=0)
        return 0.5 * float(np.sum(np.log(v))), e / (n * v)
    S = e.T @ e / n
    signo, ld = np.linalg.slogdet(S)
    if signo <= 0:
        raise np.linalg.LinAlgError("Covarianza singular.")
    return 0.5 * float(ld), np.linalg.solve(S, e.T).T / n


class _Problema:
    """Verosimilitud condicional de unos scores tipificados, como función de un vector.

    Parámetros
    ----------
    y : np.ndarray (n, k)
        Scores tipificados.
    ordenes : tuple[int, int, int, int]
        (p, P, q, Q).
    s : int
        Período estacional.
    diagonal : bool
        True restringe los operadores a la diagonal.

    Restricciones
    -------------
    - Uso interno de `estimar`.
    """

    def __init__(self, y, ordenes, s: int, diagonal: bool):
        """Guarda los datos y el tamaño de cada bloque.

        Parámetros
        ----------
        Los de la clase (ver `_Problema`).

        Restricciones
        -------------
        - Ninguna propia.
        """
        self.y, self.ordenes, self.s, self.diagonal = y, ordenes, s, diagonal
        self.k = y.shape[1]
        self.tam = self.k if diagonal else self.k**2
        p, P, q, Q = ordenes
        self.previas = q + Q * s                                  # innovaciones de arranque
        self.largo = sum(ordenes) * self.tam                      # parámetros sin el arranque

    def matrices(self, x) -> list[list]:
        """Vector de parámetros a los cuatro grupos de operadores.

        Parámetros
        ----------
        x : np.ndarray
            Parámetros; se ignora el arranque.

        Devuelve
        --------
        list[list[np.ndarray (k, k)]]
            [Phi, Phi_s, Theta, Theta_s].

        Restricciones
        -------------
        - Al menos (p + P + q + Q) * tam entradas.
        """
        B = [np.diag(b) if self.diagonal else b.reshape(self.k, self.k)
             for b in np.reshape(x[:self.largo], (-1, self.tam))]
        c = np.cumsum((0, *self.ordenes))
        return [B[c[g]:c[g + 1]] for g in range(4)]

    def vector(self, grupos) -> np.ndarray:
        """Inversa de `matrices`.

        Parámetros
        ----------
        grupos : list[list[np.ndarray (k, k)]]
            Los cuatro grupos.

        Devuelve
        --------
        np.ndarray
            Parámetros apilados.

        Restricciones
        -------------
        - Con operadores diagonales descarta lo que esté fuera de la diagonal.
        """
        return np.concatenate([np.diag(B) if self.diagonal else B.ravel()
                               for g in grupos for B in g])

    def __call__(self, x) -> tuple[float, np.ndarray]:
        """Valor y gradiente.

        Parámetros
        ----------
        x : np.ndarray
            Parámetros, seguidos de las filas de arranque r_0.

        Devuelve
        --------
        tuple[float, np.ndarray]
            (1/2) log det Sigma(x) y su gradiente; un valor muy grande si la recursión desborda.

        Restricciones
        -------------
        - Un MA no invertible devuelve el valor muy grande: el optimizador se queda en la región
          invertible.
        """
        Phi, Phis, The, Thes = self.matrices(x)
        A, M = expandir(Phi, Phis, self.s), expandir(The, Thes, self.s)
        y, L, n, q = self.y, max(A, default=0), self.y.shape[0], self.previas
        if max(radio(dict(enumerate(The, 1))), radio(dict(enumerate(Thes, 1)))) >= 1:
            return _GRANDE, np.zeros_like(x)
        with np.errstate(all="ignore"):
            r = y[L:] - sum((y[L - l:n - l] @ C.T for l, C in A.items()), 0)
            r = np.vstack([x[self.largo:].reshape(q, self.k), r])
            ab = _banda(M, *r.shape) if M else None
            e = _resolver(ab, r)
            if not np.isfinite(e).all() or np.abs(e).max() > 1e8:
                return _GRANDE, np.zeros_like(x)
            try:
                f, g = _objetivo(e, self.diagonal)
            except np.linalg.LinAlgError:
                return _GRANDE, np.zeros_like(x)
            lam = _resolver(ab, g, traspuesta=True)
        gA = {l: -lam[q:].T @ y[L - l:n - l] for l in A}
        gM = {l: lam[l:].T @ e[:-l] for l in M}
        grupos = [*gradiente_factores(gA, Phi, Phis, self.s),
                  *gradiente_factores(gM, The, Thes, self.s)]
        return f, np.concatenate([self.vector(grupos), lam[:q].ravel()])


def _mco(Y, bloques, diagonal: bool) -> list:
    """MCO de Y sobre bloques de regresores, un operador por bloque.

    Parámetros
    ----------
    Y : np.ndarray (n, k)
        Respuesta.
    bloques : list[np.ndarray (n, k)]
        Regresores, uno por operador.
    diagonal : bool
        True ajusta cada score sólo con sus propios regresores.

    Devuelve
    --------
    list[np.ndarray (k, k)]
        Un operador por bloque.

    Restricciones
    -------------
    - Al menos un bloque.
    """
    k = Y.shape[1]
    if diagonal:
        c = np.stack([np.linalg.lstsq(np.column_stack([b[:, j] for b in bloques]), Y[:, j],
                                      rcond=None)[0] for j in range(k)], axis=1)
        return [np.diag(f) for f in c]
    B = np.linalg.lstsq(np.hstack(bloques), Y, rcond=None)[0]
    return [B[a * k:(a + 1) * k].T for a in range(len(bloques))]


def _inicial(y, ordenes, s: int, diagonal: bool) -> list[list]:
    """Punto inicial de Hannan y Rissanen, sin el cruce de los factores.

    Parámetros
    ----------
    y : np.ndarray (n, k)
        Scores tipificados.
    ordenes : tuple[int, int, int, int]
        (p, P, q, Q).
    s : int
        Período estacional.
    diagonal : bool
        Operadores diagonales.

    Devuelve
    --------
    list[list[np.ndarray (k, k)]]
        [Phi, Phi_s, Theta, Theta_s], con el MA encogido hasta ser invertible.

    Restricciones
    -------------
    - El largo de la autorregresión previa se recorta según n y k.
    """
    (p, P, q, Q), (n, k) = ordenes, y.shape
    atras = lambda v, l: np.vstack([np.zeros((l, k)), v[:-l]])
    rez_ar = [*range(1, p + 1), *(j * s for j in range(1, P + 1))]
    rez_ma = [*range(1, q + 1), *(j * s for j in range(1, Q + 1))]
    ini, bloques = max([0, *rez_ar]), [atras(y, l) for l in rez_ar]
    if rez_ma:
        largo = max(rez_ma + rez_ar) + s
        largo = max(1, min(largo, n // 4 if diagonal else n // (4 * k)))
        previos = [atras(y, l) for l in range(1, largo + 1)]
        C = _mco(y[largo:], [b[largo:] for b in previos], diagonal)
        e = y - sum(b @ A.T for A, b in zip(C, previos))
        e[:largo] = 0.0
        bloques += [-atras(e, l) for l in rez_ma]
        ini = max(ini, min(largo + max(rez_ma), n // 2))
    B = _mco(y[ini:], [b[ini:] for b in bloques], diagonal)
    grupos = [B[:p], B[p:p + P], B[p + P:p + P + q], B[p + P + q:]]
    while radio(expandir(grupos[2], grupos[3], s)) > 0.95:
        grupos[2:] = [[0.7 * C for C in g] for g in grupos[2:]]
    return grupos


def estimar(w, orden, estacional, diagonal: bool = False, max_iter: int = 500) -> dict:
    """Estima el SARMA de los scores por máxima verosimilitud condicional.

    Parámetros
    ----------
    w : np.ndarray (n, k)
        Scores de media cero, ya diferenciados.
    orden : tuple[int, int]
        (p, q).
    estacional : tuple[int, int, int]
        (P, Q, s).
    diagonal : bool, por defecto False
        True: un SARMA univariado por score.
    max_iter : int, por defecto 500
        Tope de iteraciones de L-BFGS-B.

    Devuelve
    --------
    dict
        "Phi", "Phi_s", "Theta", "Theta_s" (listas de matrices), "A" y "M" (expandidos),
        "sigma" (k, k), "convergio" y "n_parametros".

    Restricciones
    -------------
    - Más ecuaciones que coeficientes por score (ValueError) y varianza positiva en cada uno.
    - Objetivo no convexo si hay MA: es un óptimo local, desde el mejor de dos puntos iniciales.
    """
    (p, q), (P, Q, s) = orden, estacional
    n, k = w.shape
    ordenes = (p, P, q, Q)
    por_ecuacion = sum(ordenes) * (1 if diagonal else k)
    if n - p - P * s <= por_ecuacion + k:
        raise ValueError(f"Muy pocas curvas ({n}) para {por_ecuacion} coeficientes por score.")
    if sum(ordenes) == 0:
        grupos, ok, npar = [[], [], [], []], True, 0
    else:
        esc = np.sqrt(np.mean(w**2, axis=0))
        prob = _Problema(w / esc, ordenes, s, diagonal)
        x0 = prob.vector(_inicial(w / esc, ordenes, s, diagonal))
        x0 = np.concatenate([x0, np.zeros(prob.previas * k)])
        x0 = min((x0, np.zeros_like(x0)), key=lambda x: prob(x)[0])
        r = minimize(prob, x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=max_iter, maxfun=2 * max_iter, maxcor=20, gtol=1e-6,
                                  ftol=1e-11))
        cambio = esc[:, None] / esc[None, :]                   # vuelve a la escala de los scores
        grupos = [[B * cambio for B in g] for g in prob.matrices(r.x)]
        ok, npar = bool(r.success), prob.largo
    A, M = expandir(grupos[0], grupos[1], s), expandir(grupos[2], grupos[3], s)
    e = innovaciones(w, A, M)
    e = innovaciones(w, A, M, e.T @ e / e.shape[0]) if M else e
    return {**dict(zip(("Phi", "Phi_s", "Theta", "Theta_s"), grupos)), "A": A, "M": M,
            "sigma": e.T @ e / e.shape[0], "convergio": ok, "n_parametros": npar}
