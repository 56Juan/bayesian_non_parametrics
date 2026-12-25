"""Cuadratura trapezoidal sobre la grilla del dominio funcional.

Funciones
---------
- `pesos_trapezoidales(tau)`: calcula los pesos de la regla del trapecio, sin normalizar.
- `pesos_normalizados(tau, ...)`: calcula los pesos del dominio con masa uno, con ponderación
  opcional de τ.
- `como_dominio(tau, ...)`: lleva una grilla, o un `Dominio`, a un `Dominio`.

Clases
------
- `Dominio`: grilla y ponderación juntas: se pasa el mismo objeto a modelos y métricas.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["pesos_trapezoidales", "pesos_normalizados", "Dominio", "como_dominio"]


def pesos_trapezoidales(tau) -> np.ndarray:
    """Pesos de la regla del trapecio sobre una grilla, sin normalizar.

    Es la pieza base de `pesos_normalizados`: su suma es el largo del dominio, tau_G - tau_1.

    Parámetros
    ----------
    tau : array-like (G,)
        Puntos de la grilla, en orden creciente; puede ser irregular.

    Devuelve
    --------
    np.ndarray (G,)
        Peso de cada punto; los dos extremos llevan la mitad de su intervalo.

    Restricciones
    -------------
    - `tau` debe ser 1D con al menos 2 puntos (ValueError).
    - No se comprueba que `tau` sea creciente ni finita: una grilla desordenada da pesos negativos.
    """
    tau = np.asarray(tau, dtype=float)
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError(f"tau debe ser 1D con al menos 2 puntos; recibido {tau.shape}.")
    w = np.empty_like(tau)
    w[1:-1] = (tau[2:] - tau[:-2]) / 2.0
    w[0] = (tau[1] - tau[0]) / 2.0
    w[-1] = (tau[-1] - tau[-2]) / 2.0
    return w


def pesos_normalizados(tau, pesos_tau=None) -> np.ndarray:
    """Pesos del dominio con masa uno; `pesos_tau` pondera regiones de τ.

    Única definición de cuadratura del paquete: toda integral sobre τ usa estos pesos. `tau` puede
    ser un `Dominio`, que ya trae su ponderación (entonces `pesos_tau` no se acepta: la ponderación
    vive en un solo lugar).

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    np.ndarray (G,)
        Pesos no negativos que suman 1; con un `Dominio`, una copia de `tau.w`.

    Restricciones
    -------------
    - `pesos_tau` debe tener un valor no negativo por punto de `tau` (ValueError).
    - La masa total debe ser finita y positiva (ValueError): no sirven grillas con NaN ni
      ponderaciones nulas.
    """
    if isinstance(tau, Dominio):
        if pesos_tau is not None:
            raise ValueError("El Dominio ya incluye pesos_tau; no pasarlo por separado.")
        return tau.w.copy()
    w = pesos_trapezoidales(tau)
    if pesos_tau is not None:
        v = np.asarray(pesos_tau, dtype=float).ravel()
        if v.size != w.size or np.any(v < 0):
            raise ValueError("pesos_tau debe tener un valor no negativo por punto de tau.")
        w = w * v
    masa = float(w.sum())
    if not np.isfinite(masa) or masa <= 0:
        raise ValueError("Los pesos del dominio no suman un valor positivo.")
    return w / masa


@dataclass(frozen=True, eq=False)
class Dominio:
    """Grilla y ponderación juntas: se pasa el mismo objeto a modelos y métricas.

    Evita que un modelo y su evaluación usen pesos distintos. Es inmutable y se compara por
    identidad.

    Parámetros
    ----------
    tau : array-like (G,)
        Puntos de la grilla, en orden creciente.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    w : np.ndarray (G,)
        Pesos de cuadratura normalizados, calculados al construir.

    Restricciones
    -------------
    - Las de `pesos_normalizados`: grilla 1D con al menos 2 puntos y ponderación no negativa del
      mismo largo.
    """

    tau: np.ndarray
    pesos_tau: np.ndarray | None = None
    w: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        """Convierte los campos a arreglos de floats y calcula `w`.

        Usa `object.__setattr__` porque la dataclass es inmutable.

        Devuelve
        --------
        None
            Deja fijados `tau`, `pesos_tau` y `w`.

        Restricciones
        -------------
        - ValueError si la grilla o la ponderación no son válidas (ver `pesos_normalizados`).
        """
        tau = np.asarray(self.tau, dtype=float)
        pt = None if self.pesos_tau is None else np.asarray(self.pesos_tau, dtype=float).ravel()
        object.__setattr__(self, "tau", tau)
        object.__setattr__(self, "pesos_tau", pt)
        object.__setattr__(self, "w", pesos_normalizados(tau, pt))


def como_dominio(tau, pesos_tau=None) -> Dominio:
    """Lleva una grilla, o un `Dominio`, a un `Dominio`.

    Permite que modelos y métricas acepten las dos formas con el mismo argumento.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    Dominio
        El mismo objeto si `tau` ya lo era; si no, uno nuevo.

    Restricciones
    -------------
    - `pesos_tau` no se acepta junto con un `Dominio` (ValueError).
    """
    if isinstance(tau, Dominio):
        if pesos_tau is not None:
            raise ValueError("El Dominio ya incluye pesos_tau; no pasarlo por separado.")
        return tau
    return Dominio(tau, pesos_tau)
