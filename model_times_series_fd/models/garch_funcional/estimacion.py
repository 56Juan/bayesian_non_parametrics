"""Estimacion del FGARCH(1,1)-X: valores iniciales y optimizacion con gradiente exacto.

mco (por defecto): minimos cuadrados de Aue, Horvath y Pellatt (2017, sec. 3) sobre las
    proyecciones de y^2. Con una base no negativa se impone d, A, B, C >= 0 (el modelo del
    paper exige delta, alpha, beta >= 0); con una base con signos (p. ej. autofunciones)
    no hay cotas.
qml: cuasi-verosimilitud sobre las proyecciones (extension); exige base no negativa,
    d > 0, A, B, C >= 0.

Los datos se escalan para estabilizar; A y B no cambian con la escala, d y C se reescalan.

Funciones
---------
- `valores_iniciales(gram, u0, exogena, ...)`: calcula el punto de partida del optimizador para una
  base no negativa.
- `valores_iniciales_con_signo(gram, u0, exogena, ...)`: calcula el punto de partida del
  optimizador para una base con signos.
- `estimar_qml(gram, U, Zx, exogena, ...)`: estima el FGARCH(1,1)-X por cuasi-verosimilitud sobre
  las proyecciones.
- `estimar_mco(gram, U, Zx, exogena, ...)`: estima el FGARCH(1,1)-X por los mínimos cuadrados del
  paper.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize, nnls

from .recursion import desempacar, empacar, mco_y_gradiente, qml_y_gradiente

__all__ = ["valores_iniciales", "valores_iniciales_con_signo", "estimar_qml", "estimar_mco"]

_REINICIOS_MCO = 2


def valores_iniciales(gram, u0, exogena: bool, a: float = 0.1, b: float = 0.8) -> np.ndarray:
    """Punto de partida del optimizador para una base no negativa.

    GARCH diagonal con persistencia a + b cuya media incondicional reproduce u0.

    Parámetros
    ----------
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    u0 : np.ndarray (M,)
        Media de las proyecciones de y².
    exogena : bool
        True si theta incluye la matriz C.
    a : float, por defecto 0.1
        Persistencia asignada a A.
    b : float, por defecto 0.8
        Persistencia asignada a B.

    Devuelve
    --------
    np.ndarray
        theta inicial, [d, vec(A), vec(B), vec(C)?], con entradas no negativas y C = 0.

    Restricciones
    -------------
    - a, b >= 0 y a + b < 1; no se valida.
    - Pensado para una base no negativa: usa mínimos cuadrados no negativos.
    """
    M = gram.shape[0]
    s_bar, _ = nnls(gram, u0)
    s_bar = np.maximum(s_bar, 1e-6 * max(s_bar.max(), 1e-12))
    D = np.diag(s_bar / np.maximum(u0, 1e-300))
    return empacar((1 - a - b) * s_bar, a * D, b * D, np.zeros((M, M)) if exogena else None)


def valores_iniciales_con_signo(gram, u0, exogena: bool, a: float = 0.1, b: float = 0.8) -> np.ndarray:
    """Punto de partida del optimizador para una base con signos.

    Cumple (A + B) Gram = (a + b) I, con media incondicional Gram^{-1} u0.

    Parámetros
    ----------
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    u0 : np.ndarray (M,)
        Media de las proyecciones de y².
    exogena : bool
        True si theta incluye la matriz C.
    a : float, por defecto 0.1
        Persistencia asignada a A.
    b : float, por defecto 0.8
        Persistencia asignada a B.

    Devuelve
    --------
    np.ndarray
        theta inicial, [d, vec(A), vec(B), vec(C)?], con C = 0.

    Restricciones
    -------------
    - a + b < 1; no se valida. LinAlgError si la Gram es singular.
    """
    M = gram.shape[0]
    Gi = np.linalg.inv(gram)
    return empacar((1 - a - b) * (Gi @ u0), a * Gi, b * Gi, np.zeros((M, M)) if exogena else None)


def estimar_qml(gram, U, Zx, exogena: bool, maxiter: int = 2000) -> dict:
    """Estima el FGARCH(1,1)-X por cuasi-verosimilitud sobre las proyecciones.

    Minimiza con L-BFGS-B y gradiente exacto, con d > 0 y A, B, C >= 0. Los datos se escalan para
    estabilizar.

    Parámetros
    ----------
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    U : np.ndarray (n, M)
        Proyecciones u_t = <y_t², φ>, una fila por día.
    Zx : np.ndarray (n, M)
        Proyecciones de la exógena; ceros si no hay.
    exogena : bool
        True si theta incluye la matriz C.
    maxiter : int, por defecto 2000
        Iteraciones máximas del optimizador.

    Devuelve
    --------
    dict
        d, A, B, C en la escala original de U; u0, z0, qml, objetivo (= qml) y optim (resultado de
        SciPy).

    Restricciones
    -------------
    - Exige una base no negativa, de modo que U > 0; no se valida aquí (lo hace `FGARCH11`).
    - Si el optimizador no converge emite un aviso y devuelve el último punto.
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    """
    M = gram.shape[0]
    u0, z0 = U.mean(axis=0), Zx.mean(axis=0)
    escala = float(u0.mean())
    Un, u0n = U / escala, u0 / escala
    n_param = M + (3 if exogena else 2) * M * M
    cotas = [(1e-10, None)] * M + [(0.0, None)] * (n_param - M)
    res = minimize(qml_y_gradiente, valores_iniciales(gram, u0n, exogena),
                   args=(gram, Un, Zx, u0n, z0, exogena), jac=True, method="L-BFGS-B",
                   bounds=cotas, options={"maxiter": maxiter})
    if not res.success:
        warnings.warn(f"L-BFGS-B no convergio: {res.message}")
    d, A, B, C = desempacar(res.x, M, exogena)
    qml = float(res.fun + np.log(escala) * M)
    return {"d": d * escala, "A": A, "B": B, "C": C * escala, "u0": u0, "z0": z0,
            "qml": qml, "objetivo": qml, "optim": res}


def estimar_mco(gram, U, Zx, exogena: bool, positividad: bool = True, inicio: str = "intercepto",
                maxiter: int = 2000) -> dict:
    """Estima el FGARCH(1,1)-X por los mínimos cuadrados del paper.

    Q no es convexa y su valle es estrecho cerca de la raíz unitaria: L-BFGS-B se reinicia (memoria
    nueva) desde el óptimo hasta que deja de mejorar.

    Parámetros
    ----------
    gram : np.ndarray (M, M)
        Gram de la base, simétrica y definida positiva.
    U : np.ndarray (n, M)
        Proyecciones u_t = <y_t², φ>, una fila por día.
    Zx : np.ndarray (n, M)
        Proyecciones de la exógena; ceros si no hay.
    exogena : bool
        True si theta incluye la matriz C.
    positividad : bool, por defecto True
        True impone d, A, B, C >= 0 (base no negativa); False no pone cotas.
    inicio : {"intercepto", "cero", "media"}, por defecto 'intercepto'
        Tratamiento del pasado no observado (ver `mco_y_gradiente`).
    maxiter : int, por defecto 2000
        Iteraciones máximas de cada corrida del optimizador.

    Devuelve
    --------
    dict
        d, A, B, C en la escala original de U; u0, z0, qml (None), objetivo y optim. `objetivo` es
        Q = (1/N) Σ ||u_t - v_t||² en coordenadas ortonormales, en unidades originales.

    Restricciones
    -------------
    - ValueError si las proyecciones son todas nulas o no finitas.
    - La Gram debe ser definida positiva (LinAlgError de Cholesky).
    - Si el optimizador no converge emite un aviso; el óptimo puede ser local.
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    """
    M = gram.shape[0]
    L = np.linalg.cholesky(gram)
    Uo = solve_triangular(L, U.T, lower=True).T          # proyecciones en la base ortonormal
    u0, z0 = U.mean(axis=0), Zx.mean(axis=0)
    escala = float(np.sqrt(np.mean(Uo**2)))
    if not np.isfinite(escala) or escala <= 0:
        raise ValueError("Las curvas al cuadrado son identicamente nulas.")
    Un, Uon, u0n = U / escala, Uo / escala, u0 / escala
    n_param = M + (3 if exogena else 2) * M * M
    cotas = [(0.0, None) if positividad else (None, None)] * n_param
    x0 = (valores_iniciales if positividad else valores_iniciales_con_signo)(gram, u0n, exogena)
    args = (L, gram, Un, Uon, Zx, u0n, z0, exogena, inicio)
    opciones = {"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-8}
    res = minimize(mco_y_gradiente, x0, args=args, jac=True, method="L-BFGS-B",
                   bounds=cotas, options=opciones)
    for _ in range(_REINICIOS_MCO):
        otro = minimize(mco_y_gradiente, res.x, args=args, jac=True, method="L-BFGS-B",
                        bounds=cotas, options=opciones)
        mejora = res.fun - otro.fun
        if mejora > 0:
            res = otro
        if mejora <= 1e-8 * abs(res.fun):
            break
    if not res.success:
        warnings.warn(f"L-BFGS-B no convergio: {res.message}")
    d, A, B, C = desempacar(res.x, M, exogena)
    return {"d": d * escala, "A": A, "B": B, "C": C * escala, "u0": u0, "z0": z0,
            "qml": None, "objetivo": float(res.fun) * escala**2, "optim": res}
