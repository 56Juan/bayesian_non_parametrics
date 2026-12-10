"""Base de tramos: indicadoras de bloques consecutivos de `largo` puntos de la grilla.

phi_b = 1_b / sqrt(sum_{g en b} w_g): soportes disjuntos, asi que Phi^T W Phi = I exacta
en la grilla. El ajuste de una curva es su media ponderada en cada bloque.
"""

from __future__ import annotations

import numpy as np

from ...utils.quadrature import como_dominio
from ..suavizado import Suavizador

__all__ = ["BaseTramos"]


class BaseTramos(Suavizador):
    """Atributos: `largo`, `bloque_` (bloque de cada punto), `soportes_` ([tau_ini, tau_fin])."""

    nombre = "tramos"

    def __init__(self, tau, largo: int, pesos_tau=None):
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
