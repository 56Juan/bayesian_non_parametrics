"""Splinets: B-splines ortonormalizados (Liu, Nassar y Podgórski), como el paquete R `Splinets`.

Port de `Splinets::splinet` (version 1.5.1). Cada funcion es una combinacion lineal de
los B-splines normalizados en L2; los coeficientes salen de ortogonalizar con el producto
interno L2 continuo de los splines (exacto, Gauss-Legendre por tramo entre nudos), no con
el de la grilla:

- "gram_schmidt" (type="gsob"): Gram-Schmidt de izquierda a derecha (`grscho`).
- "bilateral" (type="twob"): Gram-Schmidt simetrico desde ambos extremos (`sgrscho`).
- "splinet" (type="spnt"): red diadica (`dyadiag`, `dyadicsplinet`).

Mismo orden de columnas y mismo signo que `splinet(...)$os` evaluado con `evspline`.

La red se arma en s = (tau - tau_1) / largo, con largo = tau_G - tau_1 (no periodica) o
P = (tau_G - tau_1) G / (G - 1) (periodica, como `BaseFourier`): asi la norma L2 de Splinets
(ortonormal en s) es la de los pesos normalizados de masa 1, y Phi^T W Phi ~ I.

No periodica, `borde`:
- "extendido" (por defecto): `grado` intervalos mas a cada lado de [tau_1, tau_G]; K = n + grado
  (n intervalos en [tau_1, tau_G]). Restringido a la grilla es el espacio de `BaseBSpline` con
  el mismo K; la base es ortonormal en la red extendida, no en la grilla.
- "cero": nudos en [tau_1, tau_G], sólo los B-splines con soporte completo dentro (K = n - grado
  + 1, n nudos interiores): la base y sus derivadas hasta el grado - 1 se anulan en tau_1 y tau_G,
  asi que una curva que no vale cero ahi queda con error de borde.
Periodica: K = n + 1 (los ultimos `grado` B-splines dan la vuelta).
Tal como en R, "gram_schmidt" periodica usa la matriz de Gram en banda (`bandmatrix`), sin
los productos entre los B-splines que dan la vuelta y los primeros: el resultado no es
exactamente ortonormal.

Clases
------
- `BaseSplinet`: B-splines ortonormalizados de soporte casi local, evaluados en la grilla; hereda
  los métodos de `Suavizador`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from ..suavizado import Suavizador

__all__ = ["BaseSplinet", "METODOS"]

METODOS = {"splinet": "spnt", "gram_schmidt": "gsob", "bilateral": "twob"}


# --- ortogonalizacion (port literal de Splinets) ---

def _grscho(A, H):
    """Gram-Schmidt de izquierda a derecha sobre las columnas de A (`grscho` de Splinets).

    Parámetros
    ----------
    A : np.ndarray (r, m)
        Matriz cuyas columnas se combinan; con la identidad, la salida son los coeficientes.
    H : np.ndarray (m, m)
        Gram de las columnas de A, simétrica y definida positiva.

    Devuelve
    --------
    np.ndarray (r, m)
        Columnas ortonormales en el producto interno H.

    Restricciones
    -------------
    - H debe ser definida positiva; si no, aparecen NaN por raíces de números negativos.
    - No modifica A ni H.
    """
    A, H = A.astype(float).copy(), H.astype(float).copy()
    nb = H.shape[0]
    B = A.copy()
    B[:, 0] = A[:, 0] / np.sqrt(H[0, 0])
    for i in range(nb - 1):
        fila = H[i, i + 1:].copy()
        A[:, i + 1:] -= np.outer(A[:, i], fila) / H[i, i]
        H[i + 1:, i + 1:] -= np.outer(fila, fila) / H[i, i]
        B[:, i + 1] = A[:, i + 1] / np.sqrt(H[i + 1, i + 1])
    return B


def _symo(X, h):
    """Ortonormaliza simétricamente un par de columnas de norma uno.

    Parámetros
    ----------
    X : np.ndarray (r, 2)
        Dos columnas de norma uno.
    h : float
        Producto interno entre ellas.

    Devuelve
    --------
    np.ndarray (r, 2)
        Par ortonormal, tratado de forma simétrica.

    Restricciones
    -------------
    - |h| < 1; con |h| = 1 las columnas son colineales y hay división por cero.
    """
    a1 = (1 / np.sqrt(1 + h) + 1 / np.sqrt(1 - h)) / 2
    a2 = (1 / np.sqrt(1 + h) - 1 / np.sqrt(1 - h)) / 2
    return np.column_stack([a1 * X[:, 0] + a2 * X[:, 1], a2 * X[:, 0] + a1 * X[:, 1]])


def _sgrscho(A, H):
    """Gram-Schmidt simétrico desde ambos extremos hacia el centro (`sgrscho` de Splinets).

    Parámetros
    ----------
    A : np.ndarray (r, m) o None
        Matriz cuyas columnas se combinan; None equivale a la identidad.
    H : np.ndarray (m, m)
        Gram de las columnas de A, simétrica y definida positiva.

    Devuelve
    --------
    np.ndarray (r, m)
        Columnas ortonormales; con A = None, los coeficientes (m, m).

    Restricciones
    -------------
    - H debe ser simétrica y definida positiva; no se valida.
    """
    nb = H.shape[0]
    m = nb // 2
    I = np.eye(nb)
    B = np.eye(nb)
    J = np.r_[2 * np.arange(1, m + 1) - 1, 2 * np.arange(1, m + 1)] - 1
    K = np.r_[np.arange(nb, nb - m, -1), np.arange(1, m + 1)] - 1
    BR = np.zeros((nb, 2 * m))
    HR = np.zeros((2 * m, 2 * m))
    BR[:, J] = I[:, K]
    HR[np.ix_(J, J)] = H[np.ix_(K, K)]
    J = np.r_[J, nb - 1]
    K = np.r_[np.arange(1, m + 1), np.arange(nb, nb - m, -1), m + 1] - 1
    BL = np.zeros((nb, nb))
    HL = np.zeros((nb, nb))
    BL[:, J] = I[:, K]
    HL[np.ix_(J, J)] = H[np.ix_(K, K)]
    BL = _grscho(BL, HL)
    BR = _grscho(BR, HR) if m > 0 else BR
    B[:, m] = BL[:, nb - 1]
    for i in range(1, m + 1):
        X = np.column_stack([BL[:, 2 * i - 2], BR[:, 2 * i - 2]])
        h = X[:, 0] @ H @ X[:, 1]
        B[:, [i - 1, nb - i]] = _symo(X, h)
    return B if A is None else A @ B


def _grupos(n, k):
    """Reparte n posiciones consecutivas en grupos de tamaño k.

    Parámetros
    ----------
    n : int
        Número de posiciones.
    k : int
        Tamaño del grupo.

    Devuelve
    --------
    np.ndarray (k, n / k)
        Posiciones 0..n-1, un grupo por columna.

    Restricciones
    -------------
    - k debe dividir a n (ValueError de `reshape`).
    """
    return np.arange(n).reshape(k, -1, order="F")


def _motor_diadico(A, H, index, k, toep):
    """Un nivel de la red diádica (`dyadic_engine` de Splinets).

    Ortonormaliza los grupos impares del nivel y les quita a los pares su proyección sobre los
    vecinos.

    Parámetros
    ----------
    A : np.ndarray (d, d)
        Coeficientes de partida (la identidad).
    H : np.ndarray (d, d)
        Gram en el nivel actual.
    index : np.ndarray de int
        Columnas que siguen activas en este nivel.
    k : int
        Grado del spline; también es el tamaño de cada grupo de la red.
    toep : bool
        True si la Gram es Toeplitz (nudos equiespaciados): calcula un grupo y lo repite.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray]
        (A, H): coeficientes del nivel y Gram para el siguiente, ambos (d, d).

    Restricciones
    -------------
    - `index` debe tener un número impar de grupos de tamaño k.
    - Función interna: no valida sus argumentos.
    """
    A, H, H0 = A.copy(), H.copy(), H.copy()
    ig = _grupos(index.size, k)
    ng = ig.shape[1]
    ix = np.ix_
    if not toep:
        if k > 1:
            for g in range(0, ng, 2):
                s = index[ig[:, g]]
                A[ix(s, s)] = _sgrscho(A[ix(s, s)], H[ix(s, s)])
            for g in range(1, ng, 2):
                C, L, R = (index[ig[:, g + d]] for d in (0, -1, 1))
                H[ix(L, C)] = A[:, L].T @ H @ A[:, C]
                H[ix(C, L)] = H[ix(L, C)].T
                H[ix(R, C)] = A[:, R].T @ H @ A[:, C]
                H[ix(C, R)] = H[ix(R, C)].T
        for g in range(1, ng, 2):
            C, L, R = (index[ig[:, g + d]] for d in (0, -1, 1))
            HL, HR = H[ix(L, C)], H[ix(R, C)]
            A[ix(L, C)] = -A[ix(L, L)] @ HL
            A[ix(R, C)] = -A[ix(R, R)] @ HR
    else:
        C, L, R = (index[ig[:, 1 + d]] for d in (0, -1, 1))
        if k > 1:
            s = index[ig[:, 0]]
            A[ix(s, s)] = _sgrscho(A[ix(s, s)], H[ix(s, s)])
            for g in range(2, ng, 2):
                s2 = index[ig[:, g]]
                A[ix(s2, s2)] = A[ix(s, s)]
            H[ix(L, C)] = A[:, L].T @ H @ A[:, C]
            H[ix(C, L)] = H[ix(L, C)].T
            H[ix(R, C)] = A[:, R].T @ H @ A[:, C]
            H[ix(C, R)] = H[ix(R, C)].T
            for g in range(3, ng, 2):
                C2, L2, R2 = (index[ig[:, g + d]] for d in (0, -1, 1))
                H[ix(L2, C2)] = H[ix(L, C)]
                H[ix(C2, L2)] = H[ix(C, L)]
                H[ix(R2, C2)] = H[ix(R, C)]
                H[ix(C2, R2)] = H[ix(C, R)]
        AL = -A[ix(L, L)] @ H[ix(L, C)]
        AR = -A[ix(R, R)] @ H[ix(R, C)]
        A[ix(L, C)], A[ix(R, C)] = AL, AR
        for g in range(3, ng, 2):
            C2, L2, R2 = (index[ig[:, g + d]] for d in (0, -1, 1))
            A[ix(L2, C2)], A[ix(R2, C2)] = AL, AR
    Hn = np.eye(A.shape[0])
    t = index[ig[:, 1::2].ravel(order="F")]
    Hn[ix(t, t)] = A[:, t].T @ H0 @ A[:, t]
    return A, Hn


def _splinet_diadico(A, H, k, toep=False):
    """Ortogonalización diádica completa (`dyadicsplinet` de Splinets).

    Parámetros
    ----------
    A : np.ndarray (d, d)
        Matriz cuyas columnas se combinan.
    H : np.ndarray (d, d)
        Gram de las columnas.
    k : int
        Grado del spline; también es el tamaño de cada grupo de la red.
    toep : bool, por defecto False
        True si la Gram es Toeplitz.

    Devuelve
    --------
    np.ndarray (d, d)
        Columnas ortonormales en la red diádica.

    Restricciones
    -------------
    - d debe ser k (2^N - 1) para algún entero N (ValueError).
    """
    A, H = A.astype(float).copy(), H.astype(float).copy()
    d = A.shape[0]
    N = np.log2((d + k) / k)
    if N != np.floor(N):
        raise ValueError("Las matrices no tienen la estructura diadica requerida.")
    index = np.arange(d)
    while index.size > k:
        RA, H = _motor_diadico(np.eye(d), H, index, k, toep)
        A[:, index] = A[:, index] @ RA[np.ix_(index, index)]
        index = index[_grupos(index.size, k)[:, 1::2].ravel(order="F")]
    if k > 1:
        A[:, index] = A[:, index] @ _sgrscho(None, H[np.ix_(index, index)])
    return A


def _dyadiag(H, k, toep):
    """Coeficientes de la splinet para una Gram de cualquier tamaño (`dyadiag` de Splinets).

    Si el tamaño no es diádico, completa la Gram con la identidad, ortogonaliza y recorta.

    Parámetros
    ----------
    H : np.ndarray (m, m)
        Gram en banda de los B-splines normalizados.
    k : int
        Grado del spline; también es el tamaño de cada grupo de la red.
    toep : bool
        True si la Gram es Toeplitz; sólo se aprovecha cuando el tamaño es diádico.

    Devuelve
    --------
    np.ndarray (m, m)
        Coeficientes, una columna por función.

    Restricciones
    -------------
    - H debe ser definida positiva y de ancho de banda <= k; no se valida.
    """
    m = H.shape[0]
    n = m + k - 1
    N = np.log2((n + 1) / k)
    if N != np.floor(N):
        N = int(np.ceil(N))
        n_aug = k * (2**N - 1)
        Ha = np.eye(n_aug)
        nU = (n_aug - m) // 2
        sl = slice(nU, nU + m)
        Ha[sl, sl] = H
        return _splinet_diadico(np.eye(n_aug), Ha, k, False)[sl, sl]
    return _splinet_diadico(np.eye(m), H, k, toep)


def _en_banda(H, k):
    """Anula los elementos de H fuera de la banda |i - j| <= k.

    Parámetros
    ----------
    H : np.ndarray (m, m)
        Matriz a recortar.
    k : int
        Ancho de la banda.

    Devuelve
    --------
    np.ndarray (m, m)
        Copia con ceros fuera de la banda.

    Restricciones
    -------------
    - `k` >= 0; H no se modifica.
    """
    i, j = np.indices(H.shape)
    return np.where(np.abs(i - j) <= k, H, 0.0)


def _estructura_red(n_so, k):
    """Posición de cada función en la red diádica (`net_structure` de Splinets).

    Parámetros
    ----------
    n_so : int
        Número de funciones de la splinet.
    k : int
        Grado del spline; también es el tamaño de cada grupo de la red.

    Devuelve
    --------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        (Seq_ID, supp_level, tuplet_ID), en base 1 y sin los ceros de relleno.

    Restricciones
    -------------
    - `n_so` >= 1.
    - Función interna: no valida sus argumentos.
    """
    n = n_so + k - 1
    N = int(np.ceil(np.log((n + 1) / k) / np.log(2)))
    nU = (k * 2**N - n - 1) // 2
    nD = k * 2**N - n - 1 - nU
    temp = np.r_[np.zeros(nU, int), np.arange(1, n_so + 1), np.zeros(nD, int)].reshape(k, -1, order="F")
    nt = temp.shape[1]
    nivel = np.zeros(nt, int)
    index, lv = list(range(nt)), N
    while index:
        for t in index[::2]:
            nivel[t] = lv
        lv -= 1
        index = index[1::2]
    seq = temp.ravel(order="F")
    niv = np.tile(nivel, (k, 1)).ravel(order="F")
    tup = np.tile(np.arange(1, nt + 1), (k, 1)).ravel(order="F")
    keep = seq != 0
    return seq[keep], niv[keep], tup[keep]


class BaseSplinet(Suavizador):
    """Splinet evaluada en la grilla: B-splines ortonormalizados de soporte casi local.

    `n_nudos`: en la periódica o con borde "cero", todos los nudos (extremos incluidos); en
    "extendido", los nudos en [tau_1, tau_G] (sin los agregados). Alternativamente, `K` funciones.
    Los métodos y los bordes se describen en el módulo. El ajuste es el de `Suavizador`.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    n_nudos : int o None, por defecto None
        Número de nudos equiespaciados.
    K : int o None, por defecto None
        Número de funciones, alternativa a `n_nudos`.
    grado : int, por defecto 3
        Grado de los splines.
    metodo : {"splinet", "gram_schmidt", "bilateral"}, por defecto 'splinet'
        Ortogonalización: red diádica, Gram-Schmidt o Gram-Schmidt simétrico.
    periodica : bool, por defecto False
        True para splines que dan la vuelta al dominio.
    borde : {"extendido", "cero"}, por defecto 'extendido'
        Tratamiento del borde; se ignora si `periodica`.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    nudos : np.ndarray
        Nudos en la escala de τ.
    coef_ : np.ndarray (nb, K)
        Coeficientes sobre los B-splines normalizados (columna j = función j).
    soportes_ : list[np.ndarray (m, 2)]
        Intervalos de τ donde la función j puede ser no nula: dos tramos si da la vuelta en la
        periódica; en "extendido" pueden salir de [tau_1, tau_G].
    gram_continuo_ : np.ndarray (K, K)
        Productos internos L2 en s.
    grado, metodo, periodica, borde, tipo_r : int, str, bool, str, str
        Configuración; `tipo_r` es el `type` equivalente en R.

    Restricciones
    -------------
    - Exactamente uno de `n_nudos` o `K`; `metodo` y `borde` entre los admitidos (ValueError).
    - Al menos 2 nudos y, contando los agregados, grado + 2 (ValueError); además K <= G.
    - Con "extendido" la base es ortonormal en la red extendida, no en la grilla; con "cero", una
      curva que no vale cero en los extremos queda con error de borde.
    - "gram_schmidt" periódica no es exactamente ortonormal (igual que en R).
    """

    nombre = "splinet"

    def __init__(self, tau, n_nudos: int | None = None, K: int | None = None, grado: int = 3,
                 metodo: str = "splinet", periodica: bool = False, borde: str = "extendido",
                 pesos_tau=None):
        """Arma los nudos, ortogonaliza los B-splines y los evalúa en la grilla.

        Parámetros
        ----------
        Los de la clase (ver `BaseSplinet`).

        Restricciones
        -------------
        - ValueError si la configuración no es válida o hay muy pocos nudos (ver la clase).
        """
        if metodo not in METODOS:
            raise ValueError(f"metodo debe ser uno de {list(METODOS)}.")
        if borde not in ("extendido", "cero"):
            raise ValueError('borde debe ser "extendido" o "cero".')
        if (n_nudos is None) == (K is None):
            raise ValueError("Dar exactamente uno de n_nudos o K.")
        t = np.asarray(getattr(tau, "tau", tau), dtype=float)
        k, G = grado, t.size
        extendido = not periodica and borde == "extendido"
        if n_nudos is None:
            n_nudos = K + 1 if periodica else (K - k + 1 if extendido else K + k + 1)
        n = n_nudos - 1                                 # intervalos (como en R: nudos (0:n)/n)
        if n < 1:
            raise ValueError("Se necesitan al menos 2 nudos.")
        xi = np.arange(-k, n + k + 1) / n if extendido else np.arange(n + 1) / n
        if xi.size - 2 < k or (periodica and xi.size - 2 - k + 1 < 1):
            raise ValueError(f"Se necesitan al menos grado + 2 = {k + 2} nudos.")
        largo = (t[-1] - t[0]) * G / (G - 1) if periodica else t[-1] - t[0]
        s = (t - t[0]) / largo
        self.grado, self.metodo, self.periodica = k, metodo, periodica
        self.borde = "periodica" if periodica else borde
        self.nudos = t[0] + largo * xi
        self.tipo_r = METODOS[metodo]

        nudos_b = self._nudos_bsplines(xi, k, periodica)
        Gram = self._gram(xi, k, nudos_b, 1.0 if periodica else None)
        norma = np.sqrt(np.diag(Gram))
        Gn = Gram / np.outer(norma, norma)            # Gram de los B-splines normalizados
        equid = (np.diff(xi).max() - np.diff(xi).min()) < 0.01 * 1e-7
        C = self._coeficientes(Gn, k, xi.size - 2, periodica, self.tipo_r, equid)
        self.coef_ = C
        self.gram_continuo_ = C.T @ Gn @ C            # <phi_j, phi_k> en L2 de s

        Bn = self._evaluar_bsplines(s, nudos_b, 1.0 if periodica else None) / norma
        self.soportes_ = [t[0] + largo * sp for sp in self._soportes(C, nudos_b, xi, 1.0)]
        super().__init__(tau, Bn @ C, pesos_tau)

    # --- B-splines ---
    @staticmethod
    def _nudos_bsplines(xi, k, periodica):
        """Nudos de cada B-spline de la base.

        Parámetros
        ----------
        xi : np.ndarray (n + 2,)
            Nudos en la coordenada s, en orden creciente.
        k : int
            Grado del spline; también es el tamaño de cada grupo de la red.
        periodica : bool
            True agrega los k B-splines que dan la vuelta.

        Devuelve
        --------
        list[np.ndarray (k + 2,)]
            Nudos por B-spline; los que dan la vuelta siguen más allá del último nudo.

        Restricciones
        -------------
        - Debe haber al menos k + 2 nudos.
        - Función interna: no valida sus argumentos.
        """
        n = xi.size - 2
        nb = [xi[i:i + k + 2] for i in range(n - k + 1)]
        if periodica:
            L = xi[-1] - xi[0]
            for i in range(1, k + 1):
                nb.append(np.r_[xi[n - k + i:], xi[1:i + 1] + L])
        return nb

    @staticmethod
    def _evaluar_bsplines(x, nudos_b, periodo):
        """Evalúa los B-splines sin normalizar en los puntos x.

        Parámetros
        ----------
        x : np.ndarray (r,)
            Puntos en la coordenada s.
        nudos_b : list[np.ndarray (k + 2,)]
            Nudos de cada B-spline.
        periodo : float o None
            Período de s; None si la base no es periódica.

        Devuelve
        --------
        np.ndarray (r, nb)
            Un B-spline por columna, con cero fuera de su soporte.

        Restricciones
        -------------
        - Los nudos de cada B-spline deben ser no decrecientes y no todos iguales.
        """
        cols = []
        for nb in nudos_b:
            e = BSpline.basis_element(nb, extrapolate=False)
            v = np.nan_to_num(e(x))
            if periodo is not None:
                v = v + np.nan_to_num(e(x + periodo))
            cols.append(v)
        return np.column_stack(cols)

    @classmethod
    def _gram(cls, xi, k, nudos_b, periodo):
        """Gram L2 continua de los B-splines, exacta por Gauss-Legendre en cada tramo.

        Parámetros
        ----------
        xi : np.ndarray (n + 2,)
            Nudos en la coordenada s, en orden creciente.
        k : int
            Grado del spline; también es el tamaño de cada grupo de la red.
        nudos_b : list[np.ndarray (k + 2,)]
            Nudos de cada B-spline.
        periodo : float o None
            Período de s; None si la base no es periódica.

        Devuelve
        --------
        np.ndarray (nb, nb)
            Productos internos en L2 de s.

        Restricciones
        -------------
        - Es exacta porque k + 1 nodos integran polinomios de grado 2k + 1 entre nudos
          consecutivos.
        - Función interna: no valida sus argumentos.
        """
        z, wz = np.polynomial.legendre.leggauss(k + 1)
        izq, der = xi[:-1], xi[1:]
        x = ((der - izq)[:, None] * (z + 1) / 2 + izq[:, None]).ravel()
        w = ((der - izq)[:, None] * wz / 2).ravel()
        B = cls._evaluar_bsplines(x, nudos_b, periodo)
        return B.T @ (B * w[:, None])

    # --- algoritmos de Splinets sobre la Gram normalizada ---
    @staticmethod
    def _coeficientes(Gn, k, n, periodica, tipo, equid):
        """Coeficientes de las funciones ortonormales sobre los B-splines normalizados.

        Elige el algoritmo de Splinets según el tipo y, en la periódica, agrega las funciones de
        cierre.

        Parámetros
        ----------
        Gn : np.ndarray (nb, nb)
            Gram de los B-splines normalizados.
        k : int
            Grado del spline; también es el tamaño de cada grupo de la red.
        n : int
            Número de nudos interiores.
        periodica : bool
            True si la base es periódica.
        tipo : {"gsob", "twob", "spnt"}
            Tipo de ortogonalización, con los nombres de R.
        equid : bool
            True si los nudos son equiespaciados.

        Devuelve
        --------
        np.ndarray (nb, K)
            Una columna de coeficientes por función.

        Restricciones
        -------------
        - `tipo` no se valida: cualquier otro valor cae en "spnt".
        """
        if not periodica:
            H = _en_banda(Gn, k)
            m = H.shape[0]
            if tipo == "gsob":
                return _grscho(np.eye(m), H)
            if tipo == "twob":
                return _sgrscho(np.eye(m), H)
            return _dyadiag(H, k, equid)

        nb = Gn.shape[0]                               # n + 1
        ni = n - k + 1                                 # B-splines interiores
        if tipo == "gsob":
            return _grscho(np.eye(nb), _en_banda(Gn, k))
        Hi = _en_banda(Gn[:ni, :ni], k)
        if tipo == "twob":
            Ci = _sgrscho(np.eye(ni), Hi)
            M = np.zeros((nb, nb))
            M[:ni, :ni] = Ci
            M[ni:, ni:] = np.eye(k)
            return np.column_stack([_completar(Ci, nb), _cierre(M, Gn, k)])
        Ci = _dyadiag(Hi, k, equid)
        seq, niv, tup = _estructura_red(ni, k)
        ids = list(seq[niv == 1])
        for lv in range(2, niv.max() + 1):
            t = tup[niv == lv]
            for j in (t.min(), t.max()):
                ids += list(seq[(niv == lv) & (tup == j)])
        M = np.zeros((nb, len(ids) + k))
        M[:ni, :len(ids)] = Ci[:, np.array(ids) - 1]
        M[ni:, len(ids):] = np.eye(k)
        return np.column_stack([_completar(Ci, nb), _cierre(M, Gn, k)])

    @staticmethod
    def _soportes(C, nudos_b, xi, periodo):
        """Intervalos donde cada función puede ser no nula.

        Parámetros
        ----------
        C : np.ndarray (nb, K)
            Coeficientes sobre los B-splines.
        nudos_b : list[np.ndarray (k + 2,)]
            Nudos de cada B-spline.
        xi : np.ndarray (n + 2,)
            Nudos en la coordenada s, en orden creciente.
        periodo : float
            Período de s, para partir los soportes que dan la vuelta.

        Devuelve
        --------
        list[np.ndarray (m, 2)]
            Unión de intervalos [inicio, fin] en s, por función.

        Restricciones
        -------------
        - Cada columna de C debe tener al menos un coeficiente distinto de cero.
        - El cero se compara de forma exacta: un residuo de redondeo agranda el soporte.
        """
        sop = []
        for j in range(C.shape[1]):
            usados = np.flatnonzero(C[:, j] != 0)
            tramos = []
            for i in usados:
                nb = nudos_b[i]
                if nb[-1] > xi[-1] + 1e-12 * periodo:   # da la vuelta
                    tramos += [(nb[0], xi[-1]), (xi[0], nb[-1] - periodo)]
                else:
                    tramos.append((nb[0], nb[-1]))
            tramos.sort()
            union = [list(tramos[0])]
            for ini, fin in tramos[1:]:
                if ini <= union[-1][1] + 1e-12 * periodo:
                    union[-1][1] = max(union[-1][1], fin)
                else:
                    union.append([ini, fin])
            sop.append(np.array(union))
        return sop


def _completar(Ci, nb):
    """Coeficientes de la splinet interior sobre los nb B-splines periódicos.

    Parámetros
    ----------
    Ci : np.ndarray (ni, m)
        Coeficientes sobre los B-splines interiores.
    nb : int
        Número total de B-splines.

    Devuelve
    --------
    np.ndarray (nb, m)
        Los mismos coeficientes con ceros en los B-splines que dan la vuelta.

    Restricciones
    -------------
    - nb >= ni.
    """
    out = np.zeros((nb, Ci.shape[1]))
    out[:Ci.shape[0]] = Ci
    return out


def _cierre(M, Gn, k):
    """Las k funciones que dan la vuelta en la periódica (twob y spnt de `splinet2`).

    A los k B-splines que dan la vuelta se les resta su proyección sobre las funciones de
    referencia y se ortonormalizan con `sgrscho`, como en R.

    Parámetros
    ----------
    M : np.ndarray (nb, d)
        Columnas: funciones de referencia y, al final, los k B-splines normalizados que dan la
        vuelta.
    Gn : np.ndarray (nb, nb)
        Gram de los B-splines normalizados.
    k : int
        Grado del spline; también es el tamaño de cada grupo de la red.

    Devuelve
    --------
    np.ndarray (nb, k)
        Coeficientes de las funciones de cierre.

    Restricciones
    -------------
    - Las funciones de referencia deben ser ortonormales en Gn.
    - Función interna: no valida sus argumentos.
    """
    gram = M.T @ Gn @ M
    A = -gram + 2 * np.diag(np.diag(gram))
    d = A.shape[1]
    A = A[-k:, :]
    for i in range(k):
        for j in range(d - k, d):
            if j - i != d - k:
                A[i, j] = 0.0
    S = M @ A.T                                        # s = lincomb(M, A)
    H = S.T @ Gn @ S
    return S @ _splinet_diadico(np.eye(k), H, k)
