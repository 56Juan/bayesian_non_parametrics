"""Base de tramos: indicadoras de bloques consecutivos de `largo` puntos de la grilla.

phi_b = 1_b / sqrt(sum_{g en b} w_g): soportes disjuntos, asi que Phi^T W Phi = I exacta
en la grilla. El ajuste de una curva es su media ponderada en cada bloque.

Clases
------
- `BaseTramos`: indicadoras normalizadas de bloques consecutivos de la grilla; hereda los métodos
  de `Suavizador`.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio
from ..suavizado import Suavizador

__all__ = ["BaseTramos"]


class BaseTramos(Suavizador):
    """Base de tramos: indicadoras normalizadas de bloques consecutivos de la grilla.

    Soportes disjuntos y base ortonormal exacta: el ajuste de una curva es su media ponderada en
    cada bloque.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    largo : int
        Puntos de la grilla por bloque; la base tiene K = G / largo funciones.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    largo : int
        Puntos por bloque.
    bloque_ : np.ndarray (G,)
        Bloque al que pertenece cada punto.
    soportes_ : np.ndarray (K, 2)
        [tau_ini, tau_fin] de cada bloque.

    Restricciones
    -------------
    - `largo` >= 1 y divisor de G (ValueError).
    - Cada bloque debe tener peso total positivo en el dominio.
    """

    nombre = "tramos"

    def __init__(self, tau, largo: int, pesos_tau=None):
        """Asigna los puntos a bloques y normaliza las indicadoras.

        Parámetros
        ----------
        Los de la clase (ver `BaseTramos`).

        Restricciones
        -------------
        - ValueError si `largo` no divide a G.
        """
        dominio = como_dominio(tau, pesos_tau)
        t, w = dominio.tau, dominio.w
        G = t.size
        if largo < 1 or G % largo:
            raise ValueError(f"largo = {largo} debe dividir a G = {G}.")
        bloque = np.arange(G) // largo
        Phi = (bloque[:, None] == np.arange(G // largo)[None, :]).astype(float)
        Phi /= np.sqrt(w @ Phi)
        self.largo, self.bloque_ = largo, bloque
        self.soportes_ = np.column_stack([t[::largo], t[largo - 1::largo]])
        super().__init__(dominio, Phi)
