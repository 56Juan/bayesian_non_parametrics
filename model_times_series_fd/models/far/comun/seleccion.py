"""Cómo se eligió el truncamiento de un FAR (d componentes en Bosq, rango k en KO y CCA).

`Seleccion` es lo mismo en los tres métodos: el criterio, el elegido, el RMSE_F de validación
hacia adelante de cada candidato y la validación usada. Con criterio "fijo" o "varianza" hay un
solo candidato, la regla misma, evaluada con la misma validación que "prediccion".

Funciones
---------
- `criterio_componentes(componentes)`: criterio de truncamiento según el tipo de `componentes`.

Clases
------
- `Seleccion`: elección del truncamiento de un FAR, hecha sólo con entrenamiento.
    - `tabla()`: devuelve los errores de validación en forma de tabla.
    - `de_validacion(criterio, elegido, errores, candidatos, validacion, ...)`: arma la `Seleccion`
      desde la salida de `validar_por_prediccion`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Seleccion", "CRITERIOS", "criterio_componentes"]

CRITERIOS = ("fijo", "varianza", "prediccion")


def criterio_componentes(componentes) -> str:
    """Criterio de truncamiento según el tipo de `componentes`.

    Parámetros
    ----------
    componentes : int, float o str
        Especificación del usuario (ver `FARBosq`).

    Devuelve
    --------
    str
        "fijo" (int), "varianza" (float) o "prediccion".

    Restricciones
    -------------
    - int >= 1, float en (0, 1] o "prediccion"; otro valor, incluido un bool, da ValueError.
    - El tipo importa: 1 es una componente y 1.0 es toda la varianza.
    """
    if isinstance(componentes, str):
        if componentes != "prediccion":
            raise ValueError(f"componentes de texto sólo puede ser 'prediccion'; recibido {componentes!r}.")
        return "prediccion"
    if isinstance(componentes, (bool, np.bool_)):
        raise ValueError("componentes debe ser int, float en (0, 1] o 'prediccion'.")
    if isinstance(componentes, (int, np.integer)):
        if componentes < 1:
            raise ValueError("componentes debe ser >= 1.")
        return "fijo"
    if isinstance(componentes, (float, np.floating)):
        if not 0 < componentes <= 1:
            raise ValueError("La proporción de varianza debe estar en (0, 1].")
        return "varianza"
    raise ValueError("componentes debe ser int, float en (0, 1] o 'prediccion'.")


@dataclass
class Seleccion:
    """Elección del truncamiento de un FAR, hecha sólo con entrenamiento.

    Es la misma estructura en los tres métodos. Con criterio "fijo" o "varianza" hay un solo
    candidato: la regla misma.

    Parámetros
    ----------
    criterio : {"fijo", "varianza", "prediccion"}
        Cómo se eligió.
    d : int
        Truncamiento elegido (d en Bosq; k en KO y CCA).
    errores : dict
        {candidato: RMSE_F de validación}; un candidato es d o, en KO y CCA, (k, alpha) o (k,
        suavidad).
    rmse_val : float
        RMSE_F de validación del elegido; NaN si no se pudo evaluar.
    candidatos : list
        Los probados, en orden (los no ajustables no figuran en `errores`).
    validacion : dict
        frac_val, pliegues y h_val.
    parametros : tuple[str, ...], por defecto ('d',)
        Nombre de cada coordenada del candidato: ("d",), ("k", "alpha") o ("k", "suavidad").

    Restricciones
    -------------
    - `criterio` debe ser uno de `CRITERIOS` (ValueError); el resto no se valida.
    """

    criterio: str
    d: int
    errores: dict
    rmse_val: float
    candidatos: list
    validacion: dict
    parametros: tuple = ("d",)

    def __post_init__(self):
        """Valida el criterio.

        Devuelve
        --------
        None
            Sólo valida.

        Restricciones
        -------------
        - ValueError si `criterio` no está en `CRITERIOS`.
        """
        if self.criterio not in CRITERIOS:
            raise ValueError(f"criterio debe ser uno de {CRITERIOS}; recibido {self.criterio!r}.")

    def tabla(self) -> pd.DataFrame:
        """Errores de validación en forma de tabla.

        Devuelve
        --------
        pd.DataFrame
            Una fila por candidato evaluado: sus parámetros y rmse_val.

        Restricciones
        -------------
        - Cada candidato debe tener tantas coordenadas como `parametros`.
        """
        filas = [{**dict(zip(self.parametros, c if isinstance(c, tuple) else (c,))),
                  "rmse_val": float(e)} for c, e in self.errores.items()]
        return pd.DataFrame(filas, columns=[*self.parametros, "rmse_val"])

    @staticmethod
    def de_validacion(criterio: str, elegido, errores: dict, candidatos, validacion: dict,
                      parametros=("d",)) -> "Seleccion":
        """Arma la `Seleccion` desde la salida de `validar_por_prediccion`.

        Parámetros
        ----------
        criterio : {"fijo", "varianza", "prediccion"}
            Cómo se eligió.
        elegido : int o tuple
            Candidato ganador; si es una tupla, su primera coordenada es el truncamiento.
        errores : dict
            {candidato: RMSE_F}.
        candidatos : iterable
            Los probados, en orden.
        validacion : dict
            frac_val, pliegues y h_val.
        parametros : iterable de str, por defecto ('d',)
            Nombre de cada coordenada del candidato.

        Devuelve
        --------
        Seleccion
            Con `rmse_val` NaN si el elegido no está en `errores`.

        Restricciones
        -------------
        - ValueError si `criterio` no es válido.
        """
        d = elegido[0] if isinstance(elegido, tuple) else elegido
        rmse = float(errores.get(elegido, np.nan))
        return Seleccion(criterio, int(d), dict(errores), rmse, list(candidatos), dict(validacion),
                         tuple(parametros))
