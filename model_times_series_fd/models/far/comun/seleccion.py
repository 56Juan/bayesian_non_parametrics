"""Cómo se eligió el truncamiento de un FAR (d componentes en Bosq, rango k en KO y CCA).

`Seleccion` es lo mismo en los tres métodos: el criterio, el elegido, el RMSE_F de validación
hacia adelante de cada candidato y la validación usada. Con criterio "fijo" o "varianza" hay un
solo candidato, la regla misma, evaluada con la misma validación que "prediccion".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Seleccion", "CRITERIOS"]

CRITERIOS = ("fijo", "varianza", "prediccion")


@dataclass
class Seleccion:
    """Elección del truncamiento, sólo con entrenamiento.

    criterio    "fijo", "varianza" o "prediccion".
    d           el truncamiento elegido (d en Bosq; k en KO y CCA).
    errores     {candidato: RMSE_F de validación}; un candidato es d o, en KO y CCA, (k, alpha)
                o (k, suavidad). Con "fijo" o "varianza", una sola entrada.
    rmse_val    el del elegido.
    candidatos  los probados, en orden (los no ajustables no figuran en `errores`).
    validacion  dict(frac_val, pliegues, h_val).
    parametros  nombre de cada coordenada del candidato: ("d",), ("k", "alpha"), ("k", "suavidad").
    """

    criterio: str
    d: int
    errores: dict
    rmse_val: float
    candidatos: list
    validacion: dict
    parametros: tuple = ("d",)

    def __post_init__(self):
        if self.criterio not in CRITERIOS:
            raise ValueError(f"criterio debe ser uno de {CRITERIOS}; recibido {self.criterio!r}.")

    def tabla(self) -> pd.DataFrame:
        """Una fila por candidato evaluado: sus parámetros y rmse_val."""
        filas = [{**dict(zip(self.parametros, c if isinstance(c, tuple) else (c,))),
                  "rmse_val": float(e)} for c, e in self.errores.items()]
        return pd.DataFrame(filas, columns=[*self.parametros, "rmse_val"])

    @staticmethod
    def de_validacion(criterio: str, elegido, errores: dict, candidatos, validacion: dict,
                      parametros=("d",)) -> "Seleccion":
        """Arma la `Seleccion` desde la salida de `validar_por_prediccion`."""
        d = elegido[0] if isinstance(elegido, tuple) else elegido
        rmse = float(errores.get(elegido, np.nan))
        return Seleccion(criterio, int(d), dict(errores), rmse, list(candidatos), dict(validacion),
                         tuple(parametros))
