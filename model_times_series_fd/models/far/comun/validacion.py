"""Validación hacia adelante para elegir hiperparámetros con el entrenamiento.

Elige el candidato que minimiza el RMSE_F de pronóstico a `h` pasos (con varios h, el promedio
de los RMSE_F de cada uno) sobre el tramo final del entrenamiento (con `pliegues` > 1, ventana
expansiva sobre bloques consecutivos). La prueba no se toca: cada candidato se ajusta con las
curvas anteriores al bloque que pronostica.

Lo que se estime fuera del modelo con el entrenamiento (p. ej. la media semanal que se resta)
también debe salir sólo de las filas anteriores a cada bloque: `pliegue(a)` (n, G) es lo que
se suma a X en el bloque que empieza en a (S - S_a, ver `pipelines.etapas.CorreccionSemanal`).

Funciones
---------
- `horizontes_validacion(h)`: normaliza los horizontes de validación a una tupla ordenada y sin
  repetidos.
- `bloques_de_validacion(n, ...)`: arma los bloques consecutivos de validación al final del
  entrenamiento.
- `pronosticos_en_bloques(X, construir, bloques, hs, ...)`: pronostica fuera de muestra los días de
  cada bloque.
- `validar_por_prediccion(X, tau, construir, candidatos, ...)`: elige el candidato de menor RMSE_F
  de pronóstico en validación hacia adelante.
- `seleccionar_por_validacion(X, dominio, construir, candidatos, ...)`: hace esa elección y la
  devuelve en forma de `Seleccion`.
"""

from __future__ import annotations

import numpy as np

from ....fit.metricas import rmse_f
from ....utils.curvas import curvas
from ....utils.paralelo import repartir
from .exogenas import matriz_exogenas
from .seleccion import Seleccion

__all__ = ["bloques_de_validacion", "horizontes_validacion", "pronosticos_en_bloques",
           "validar_por_prediccion",
           "seleccionar_por_validacion"]


def horizontes_validacion(h) -> tuple[int, ...]:
    """Horizontes de validación como tupla ordenada y sin repetidos.

    Parámetros
    ----------
    h : int o iterable de int
        Un horizonte o varios, p. ej. (1, 2, 3).

    Devuelve
    --------
    tuple[int, ...]
        Horizontes en orden creciente.

    Restricciones
    -------------
    - Enteros >= 1 y al menos uno (ValueError).
    """
    hs = (h,) if np.isscalar(h) else tuple(h)
    if not hs or any(int(x) != x or x < 1 for x in hs):
        raise ValueError("h debe ser un entero >= 1 o una secuencia de ellos.")
    return tuple(sorted({int(x) for x in hs}))


def _h_guardado(h):
    """Forma en que se guarda h en `Seleccion.validacion`.

    Parámetros
    ----------
    h : int o iterable de int
        Horizonte o horizontes.

    Devuelve
    --------
    int o tuple[int, ...]
        Entero si es uno solo; tupla si son varios.

    Restricciones
    -------------
    - Las de `horizontes_validacion`.
    """
    hs = horizontes_validacion(h)
    return hs[0] if len(hs) == 1 else hs


def bloques_de_validacion(n: int, frac_val: float = 0.2, pliegues: int = 1) -> list[tuple[int, int]]:
    """Bloques consecutivos de validación al final del entrenamiento.

    Parámetros
    ----------
    n : int
        Número de curvas de entrenamiento.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.

    Devuelve
    --------
    list[tuple[int, int]]
        [(a, b)]: ajustar con X[:a] y evaluar sobre X[a:b].

    Restricciones
    -------------
    - 0 < frac_val < 1 y pliegues >= 1 (ValueError).
    - Se validan al menos 2 curvas por bloque, aunque `frac_val` dé menos; no comprueba que n
      alcance.
    """
    if not 0 < frac_val < 1:
        raise ValueError("frac_val debe estar en (0, 1).")
    if pliegues < 1:
        raise ValueError("pliegues debe ser >= 1.")
    n_val = max(int(round(frac_val * n)), 2 * pliegues)
    bordes = np.linspace(n - n_val, n, pliegues + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(bordes[:-1], bordes[1:])]


def pronosticos_en_bloques(X, construir, bloques, hs, pliegue=None, exogenas=None) -> dict:
    """Pronósticos fuera de muestra de los días de cada bloque.

    En cada bloque [a, b) el modelo se ajusta con las filas < a y pronostica, iterado, las del
    bloque. Es la base de la elección de hiperparámetros y de los errores que calibran las bandas.

    Parámetros
    ----------
    X : np.ndarray (n, G)
        Curvas de entrenamiento en orden temporal.
    construir : callable
        Función sin argumentos que devuelve un modelo sin ajustar.
    bloques : list[tuple[int, int]]
        Los de `bloques_de_validacion`.
    hs : iterable de int
        Horizontes.
    pliegue : callable o None, por defecto None
        `pliegue(a)` (n, G) se suma a X en el bloque que empieza en a.
    exogenas : array-like (n, q) o None, por defecto None
        Exógenas de los días de X; en cada bloque sus coeficientes se reestiman.

    Devuelve
    --------
    dict
        {h: (observado, pronóstico)}, cada uno con una fila por día de los bloques, en orden.

    Restricciones
    -------------
    - ValueError si el modelo no se puede ajustar en algún bloque o falta historia para algún h.
    """
    obs, pred = {k: [] for k in hs}, {k: [] for k in hs}
    Z = None if exogenas is None else matriz_exogenas(exogenas, X.shape[0])[0]
    exo = lambda a, b: {} if Z is None else {"exogenas": Z[a:b]}
    for a, b in bloques:
        Xa = X if pliegue is None else X + np.asarray(pliegue(a), dtype=float)[:X.shape[0]]
        mod = construir().ajustar(Xa[:a], **exo(0, a))
        for k in hs:
            ini = a - k - getattr(mod, "m", 1) + 1
            if ini < 0:
                raise ValueError("Entrenamiento demasiado corto para este h.")
            pred[k].append(mod.predecir(Xa[ini:b - k], k, **exo(ini, b)))
            obs[k].append(Xa[a:b])
    return {k: (np.vstack(obs[k]), np.vstack(pred[k])) for k in hs}


def _error_candidato(c, X, tau, construir, bloques, hs, corr, exogenas, pesos_tau) -> float | None:
    """RMSE_F de validación de un candidato.

    Parámetros
    ----------
    c : object
        Candidato.
    X, tau, construir, exogenas, pesos_tau
        Los de `validar_por_prediccion`.
    bloques : list[tuple[int, int]]
        Los de `bloques_de_validacion`.
    hs : tuple[int, ...]
        Horizontes.
    corr : dict o None
        {a: corrección (n, G)} de cada bloque.

    Devuelve
    --------
    float o None
        Promedio de los RMSE_F de cada h; None si no se puede ajustar.

    Restricciones
    -------------
    - Uso interno de `validar_por_prediccion`.
    """
    try:
        r = pronosticos_en_bloques(X, lambda: construir(c), bloques, hs,
                                   None if corr is None else corr.__getitem__, exogenas)
    except ValueError:
        return None
    return float(np.mean([rmse_f(o, p, tau, pesos_tau) for o, p in r.values()]))


def validar_por_prediccion(X, tau, construir, candidatos, h=1,
                           frac_val: float = 0.2, pliegues: int = 1, pesos_tau=None,
                           rtol: float = 1e-9, pliegue=None, exogenas=None, procesos=None):
    """Elige el candidato de menor RMSE_F de pronóstico en validación hacia adelante.

    En cada bloque, el candidato se ajusta con las curvas anteriores y pronostica, iterado, las del
    bloque. Gana el primero, en el orden de `candidatos`, con error <= mínimo * (1 + rtol): un
    empate numérico (p. ej. d o k sobre el rango de las curvas) no elige al candidato mayor por
    redondeo.

    Parámetros
    ----------
    X : array-like (n, G)
        Curvas de entrenamiento en orden temporal.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    construir : callable
        `construir(c)` devuelve un modelo sin ajustar (contrato `ModeloFAR`).
    candidatos : iterable
        Candidatos a probar, en orden de preferencia; deben poder ser clave de un dict.
    h : int o iterable de int, por defecto 1
        Horizonte; con varios, el error es el promedio de los RMSE_F de cada h (mismos bloques).
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    rtol : float, por defecto 1e-09
        Tolerancia relativa para declarar un empate.
    pliegue : callable o None, por defecto None
        `pliegue(a)` (n, G) se suma a X en el bloque que empieza en a: ajuste, orígenes y objetivos
        usan X + pliegue(a).
    exogenas : array-like (n, q) o None, por defecto None
        Exógenas de los días de X; en cada bloque sus coeficientes se reestiman.
    procesos : int o None, por defecto None
        Candidatos que se prueban a la vez (ver `utils.paralelo.repartir`); None, de a uno.

    Devuelve
    --------
    tuple[object, dict]
        (mejor candidato, {candidato: RMSE_F} de los ajustables).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - X sin NaN ni infinitos (ValueError).
    - Los candidatos que no se pueden ajustar o dan un error no finito se saltan; si ninguno sirve,
      ValueError.
    - Lo que se estime fuera del modelo debe entrar por `pliegue`, o la validación ve el futuro.
    """
    hs = horizontes_validacion(h)
    X = curvas(X, np.shape(X)[-1])
    bloques = bloques_de_validacion(X.shape[0], frac_val, pliegues)
    corr = None if pliegue is None else {a: pliegue(a) for a, _ in bloques}
    candidatos = list(candidatos)
    r = repartir(_error_candidato, [(c, X, tau, construir, bloques, hs, corr, exogenas, pesos_tau)
                                    for c in candidatos], procesos)
    errores = {c: e for c, e in zip(candidatos, r) if e is not None}
    validos = {c: e for c, e in errores.items() if np.isfinite(e)}
    if not validos:
        raise ValueError("Ningún candidato es ajustable con este entrenamiento.")
    minimo = min(validos.values())
    return next(c for c, e in validos.items() if e <= minimo * (1 + rtol)), errores


def seleccionar_por_validacion(X, dominio, construir, candidatos, criterio: str = "prediccion",
                               parametros=("d",), frac_val: float = 0.2, pliegues: int = 1,
                               h_val=1, pliegue=None, exogenas=None,
                               procesos=None) -> tuple[object, Seleccion]:
    """Elección del truncamiento con `validar_por_prediccion`, en forma de `Seleccion`.

    Con un solo candidato y criterio "fijo" o "varianza" evalúa la regla misma: `construir` debe
    rehacerla en cada bloque.

    Parámetros
    ----------
    X : array-like (n, G)
        Curvas de entrenamiento en orden temporal.
    dominio : Dominio
        Grilla y pesos de cuadratura.
    construir : callable
        `construir(c)` devuelve un modelo sin ajustar.
    candidatos : iterable
        Candidatos a probar, en orden de preferencia.
    criterio : {"fijo", "varianza", "prediccion"}, por defecto 'prediccion'
        Cómo se eligió, para la `Seleccion`.
    parametros : tuple[str, ...], por defecto ('d',)
        Nombre de cada coordenada del candidato.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    h_val : int o tuple[int, ...], por defecto 1
        Horizonte de la validación; con varios se promedian los RMSE_F.
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.
    exogenas : array-like (n, q) o None, por defecto None
        Exógenas de los días de X; en cada bloque sus coeficientes se reestiman.
    procesos : int o None, por defecto None
        Candidatos que se prueban a la vez; None, de a uno.

    Devuelve
    --------
    tuple[object, Seleccion]
        (elegido, `Seleccion`).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - Si ningún candidato es ajustable: ValueError con "prediccion"; con los otros criterios,
      rmse_val es NaN.
    """
    candidatos = list(candidatos)
    validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues), h_val=_h_guardado(h_val))
    try:
        elegido, errores = validar_por_prediccion(X, dominio, construir, candidatos, h_val,
                                                  frac_val, pliegues, pliegue=pliegue,
                                                  exogenas=exogenas, procesos=procesos)
    except ValueError:
        if criterio == "prediccion":
            raise
        elegido, errores = candidatos[0], {}
    return elegido, Seleccion.de_validacion(criterio, elegido, errores, candidatos, validacion,
                                            parametros)
