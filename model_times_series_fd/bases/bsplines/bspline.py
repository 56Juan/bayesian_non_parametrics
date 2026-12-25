"""Base de B-splines con nudos interiores equiespaciados (no ortonormal: Gram banda).

Clases
------
- `BaseBSpline`: base de B-splines con nudos interiores equiespaciados; hereda los métodos de
  `Suavizador`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline

from ..suavizado import Suavizador

__all__ = ["BaseBSpline"]


class BaseBSpline(Suavizador):
    """Base de B-splines con nudos interiores equiespaciados.

    Soporte local, pero no ortonormal: la Gram es banda y los coeficientes vecinos están
    correlacionados. El ajuste es el de `Suavizador`.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    K : int
        Número de funciones.
    grado : int, por defecto 3
        Grado de los polinomios (3, cúbicos).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    grado : int
        Grado de los polinomios.
    nudos : np.ndarray (K + grado + 1,)
        Nudos, con los extremos repetidos grado + 1 veces.

    Restricciones
    -------------
    - grado + 1 <= K <= G (ValueError).
    - Con K cercano a G y una grilla irregular puede haber funciones sin puntos propios y la Gram
      ser singular.
    """

    nombre = "bspline"

    def __init__(self, tau, K: int, grado: int = 3, pesos_tau=None):
        """Arma los nudos, evalúa los B-splines en la grilla y prepara el ajuste.

        Parámetros
        ----------
        Los de la clase (ver `BaseBSpline`).

        Restricciones
        -------------
        - ValueError si K < grado + 1 o K > G.
        """
        t = np.asarray(getattr(tau, "tau", tau), dtype=float)
        if K < grado + 1:
            raise ValueError(f"K={K} < grado+1={grado + 1}.")
        a, b = t[0], t[-1]
        interiores = np.linspace(a, b, K - grado + 1)[1:-1]
        nudos = np.r_[[a] * (grado + 1), interiores, [b] * (grado + 1)]
        Phi = BSpline.design_matrix(t, nudos, grado).toarray()
        self.grado, self.nudos = grado, nudos
        super().__init__(tau, Phi, pesos_tau)
