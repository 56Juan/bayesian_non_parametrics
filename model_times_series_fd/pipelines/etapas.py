"""Etapas comunes de los notebooks por metodología FAR.

Cada notebook: 1 parámetros (`guardar_configuracion`), 2 datos y partición
(`analisis.conjuntos`), 3 base y representación (`comparar_bases`, `representar`),
4 entrenamiento (en el notebook, con su método; aquí `estacionalidad_semanal`) y
5 evaluación (`evaluar_modelos`, `resumen_por_horizonte`, `pruebas_dm`,
`ljung_box_residuos`). Todo lo que se estima usa sólo las filas < i_ini.

Funciones
---------
- `guardar_configuracion(cfg, ruta)`: escribe la configuración de una corrida como JSON.
- `guardar_modelos(modelos, ruta)`: guarda los modelos ajustados en un archivo pickle.
- `guardar_pronosticos(ev, unidades, columnas, ruta, ...)`: guarda los pronósticos de la prueba en
  un CSV largo.
- `nivel_wavelet(G)`: calcula el mayor nivel J <= 5 con G divisible por 2^J.
- `construir_base(base, tau, K, ...)`: construye el suavizador de la base indicada con K funciones.
- `comparar_bases(X_ent, tau, Ks, ...)`: calcula el error de reconstrucción y el GCV según la base
  y K.
- `representar(X, tau, i_ini, ...)`: representa las curvas en una base, con K fijo o elegido por
  GCV.
- `media_semanal(X, dias)`: calcula la curva media de cada día de la semana.
- `estacionalidad_semanal(X, unidades, i_ini)`: asigna a cada fila la curva media de entrenamiento
  de su día de la semana.
- `evaluar_modelos(modelos, X, i_ini, tau, ...)`: pronostica la prueba con cada modelo ya ajustado
  y calcula sus métricas.
- `evaluar_pronosticos(pronosticos, X, i_ini, tau, ...)`: calcula las métricas de pronósticos ya
  hechos.
- `unir_evaluaciones(*evs)`: junta evaluaciones de la misma prueba (p. ej. con y sin `estacional`).
- `unir_bases(evs, tau, ...)`: junta evaluaciones de distintas bases contra la serie observada.
- `separar_errores(ev, tau, ...)`: separa el error de cada modelo en el de la base y el del
  pronóstico.
- `evaluar_en_original(ev, tau, ...)`: rehace la evaluación en la escala original de la serie.
- `resumen_por_horizonte(ev, ...)`: tabula las métricas por (h, modelo), con algunas relativas a
  una referencia.
- `pruebas_dm(ev, modelo, ...)`: aplica Diebold-Mariano a un modelo contra cada rival, por h.
- `tabla_metricas(evs, tau, ...)`: tabula todos los modelos en todas las bases, con el error
  separado en base y modelo.
- `mejores_por_validacion(modelos, representadas, observado, n, tau, grupos)`: elige el mejor modelo
  y base de cada grupo sólo con el entrenamiento.
- `describir_modelo(modelo, base, K)`: escribe la especificación de un modelo ajustado.
- `elegir_principales(seleccion, ...)`: elige el modelo principal, por familia y global, según la
  validación.
- `filtrar_dias(ev, conservar, tau, ...)`: recorta una evaluación a los días que se quieren
  conservar.
- `ljung_box_residuos(E, tau, ...)`: aplica Ljung-Box al nivel, la norma y la norma² de los
  residuos.

Clases
------
- `CorreccionSemanal`: corrección por pliegue de la media semanal en la validación hacia adelante.
    - `__call__(a)`: devuelve la corrección del bloque de validación que empieza en la fila a.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..bases.bsplines import BaseBSpline
from ..bases.fourier import BaseFourier
from ..bases.splinets import BaseSplinet
from ..bases.tramos import BaseTramos
from ..bases.wavelets import BaseWavelet
from ..bases.suavizado import elegir_K
from ..analisis.transformaciones import a_escala_original
from ..fit.metricas import descomponer_rmse, evaluar, evaluar_separado, evaluar_ventanas, rmse_f
from ..fit.pruebas import diebold_mariano, ljung_box
from ..models.far.comun.validacion import bloques_de_validacion
from ..utils.quadrature import como_dominio
from .pronostico import pronostico_modelo

__all__ = ["CorreccionSemanal", "guardar_configuracion", "guardar_modelos", "guardar_pronosticos", "nivel_wavelet", "construir_base", "comparar_bases",
           "representar", "media_semanal", "estacionalidad_semanal", "evaluar_modelos", "evaluar_pronosticos", "unir_evaluaciones",
           "unir_bases", "separar_errores", "evaluar_en_original",
           "resumen_por_horizonte", "pruebas_dm", "tabla_metricas", "mejores_por_validacion",
           "describir_modelo", "elegir_principales",
           "filtrar_dias", "ljung_box_residuos"]

BASES = ("bspline", "fourier", "splinet", "wavelet", "tramos")
NOMBRES_BASES = {"bspline": "B-splines", "fourier": "Fourier", "splinet": "splinets", "wavelet": "wavelets"}
DIAS_EXOGENAS = ("martes", "miercoles", "jueves", "viernes", "sabado", "domingo")


# ---------------------------------------------------------------- 1. parámetros

def _a_json(v):
    """Convierte un valor a tipos que admite JSON.

    Parámetros
    ----------
    v : object
        Valor a convertir; recorre dicts, listas, tuplas y conjuntos.

    Devuelve
    --------
    dict, list, str, int, float, bool o None
        Tuplas y conjuntos a listas, arreglos a listas anidadas y cualquier otro objeto a texto.

    Restricciones
    -------------
    - Las claves de los dicts pasan a texto. Un NaN se conserva y no es JSON estándar.
    """
    if isinstance(v, dict):
        return {str(k): _a_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_a_json(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def guardar_configuracion(cfg: dict, ruta) -> Path:
    """Escribe la configuración de una corrida como JSON.

    Parámetros
    ----------
    cfg : dict
        Configuración; las tuplas pasan a listas, y las fechas y rutas a texto.
    ruta : str o Path
        Archivo de salida.

    Devuelve
    --------
    Path
        La ruta escrita.

    Restricciones
    -------------
    - Crea la carpeta si no existe y sobrescribe el archivo.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(_a_json(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return ruta


def guardar_modelos(modelos, ruta) -> Path:
    """Guarda uno o varios modelos ajustados en un archivo pickle.

    Parámetros
    ----------
    modelos : ModeloFAR o dict
        Un modelo ajustado, o {etiqueta: modelo ajustado}.
    ruta : str o Path
        Archivo de salida.

    Devuelve
    --------
    Path
        La ruta escrita.

    Restricciones
    -------------
    - Los modelos deben ser serializables: un `pliegue` definido como función local no lo es (usar
      `CorreccionSemanal`).
    - Crea la carpeta y sobrescribe. Un pickle sólo se debe abrir si es de confianza.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("wb") as f:
        pickle.dump(modelos, f)
    return ruta


def guardar_pronosticos(ev: dict, unidades, columnas, ruta, con_bandas=()) -> Path:
    """Guarda los pronósticos de la prueba en un CSV largo.

    Columnas: fecha (día pronosticado), modelo, h, banda, valor ("pred", "li" o "ls") y una por τ,
    con 6 cifras significativas. El puntual va de todos los modelos; las bandas, sólo de los de
    `con_bandas`.

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_modelos` o `evaluar_pronosticos`.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    columnas : iterable de str (G,)
        Nombre de cada punto de la grilla.
    ruta : str o Path
        Archivo de salida; se comprime si termina en .gz.
    con_bandas : iterable de str, por defecto ()
        Modelos cuyas bandas se guardan.

    Devuelve
    --------
    Path
        La ruta escrita.

    Restricciones
    -------------
    - El pronóstico puntual se toma de la banda "puntual": `ev` debe traerla.
    - Los pronósticos deben ir de i_ini a T - 1, sin días filtrados.
    - Crea la carpeta y sobrescribe el archivo.
    """
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:]
    partes = []
    for (modelo, h, banda), (pred, li, ls) in ev["pronosticos"].items():
        valores = [("pred", pred)] if banda == "puntual" else []
        if modelo in con_bandas:
            valores += [("li", li), ("ls", ls)]
        for valor, M in valores:
            df = pd.DataFrame(M, columns=list(columnas))
            df.insert(0, "valor", valor)
            df.insert(0, "banda", banda if valor != "pred" else "")
            df.insert(0, "h", h)
            df.insert(0, "modelo", modelo)
            df.insert(0, "fecha", fechas)
            partes.append(df)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(partes, ignore_index=True).to_csv(ruta, index=False, float_format="%.6g")
    return ruta


# ---------------------------------------------------------------- 3. base

def nivel_wavelet(G: int) -> int:
    """Mayor J <= 5 con G divisible por 2^J (la transformada periódica es ortogonal).

    Parámetros
    ----------
    G : int
        Puntos de la grilla.

    Devuelve
    --------
    int
        Nivel entre 0 y 5; 0 si G es impar.

    Restricciones
    -------------
    - G >= 1. Un nivel 0 no sirve para `BaseWavelet`, que exige al menos 1.
    """
    J = 0
    while J < 5 and G % 2 ** (J + 1) == 0:
        J += 1
    return J


def construir_base(base: str, tau, K: int, pesos_tau=None, **opciones):
    """Construye un suavizador de la base indicada con K funciones.

    Opciones: splinet `metodo` ("splinet", "gram_schmidt", "bilateral"), `periodica` y `borde`
    ("extendido", "cero"); wavelet `familia` ("la8", "d4", "haar", "c6", ...) y `nivel` (por
    defecto `nivel_wavelet(G)`); bspline `grado`.

    Parámetros
    ----------
    base : {"bspline", "fourier", "splinet", "wavelet", "tramos"}
        Nombre de la base.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    K : int
        Número de funciones.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    **opciones : dict
        Opciones propias de la base.

    Devuelve
    --------
    Suavizador
        Base evaluada en la grilla.

    Restricciones
    -------------
    - Un K inválido para la base da ValueError: Fourier exige K impar, B-spline K >= grado + 1,
      wavelet un corte de nivel, tramos un divisor de G.
    - Fourier, wavelet y tramos ignoran sin aviso las opciones que no conocen.
    """
    dom = como_dominio(tau, pesos_tau)
    G = dom.tau.size
    if base == "bspline":
        return BaseBSpline(dom, K, **opciones)
    if base == "fourier":
        return BaseFourier(dom, K)
    if base == "splinet":
        return BaseSplinet(dom, K=K, **opciones)
    if base == "wavelet":
        familia = opciones.get("familia", "la8")
        return BaseWavelet(dom, familia, opciones.get("nivel", nivel_wavelet(G)), K=K)
    if base == "tramos":
        if K < 1 or G % K:
            raise ValueError(f"tramos: K = {K} no sirve; debe ser uno de "
                             f"{[k for k in range(1, G + 1) if G % k == 0]}.")
        return BaseTramos(dom, G // K)
    raise ValueError(f"base debe ser una de {BASES}; recibido {base!r}.")


def comparar_bases(X_ent, tau, Ks, bases=BASES, X_eval=None, pesos_tau=None,
                   opciones: dict | None = None, penalizacion: float = 1.0) -> pd.DataFrame:
    """Error de reconstrucción según la base y K, más el GCV.

    El GCV sale de `X_ent`; el error se mide en `X_eval`.

    Parámetros
    ----------
    X_ent : array-like (n, G)
        Curvas de entrenamiento.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    Ks : iterable de int
        Valores de K a probar; los inválidos para una base se saltan.
    bases : iterable de str, por defecto BASES
        Bases a comparar.
    X_eval : array-like (n_e, G) o None, por defecto None
        Curvas donde se mide el error; None usa `X_ent`.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    opciones : dict o None, por defecto None
        {base: opciones de `construir_base`}.
    penalizacion : float, por defecto 1.0
        Castigo del GCV a cada función: 1 es el GCV usual; menor que 1 deja entrar más funciones.

    Devuelve
    --------
    pd.DataFrame
        Una fila por (base, K): error_l2 (raíz del promedio de ||x - x̂||²), error_linf_medio,
        error_linf_max y gcv.

    Restricciones
    -------------
    - Curvas sin NaN y con G puntos.
    - Para elegir K sólo vale el GCV o un `X_eval` de entrenamiento.
    - Todo ValueError se lee como K inválido: un nombre de base mal escrito da una tabla vacía.
    """
    opciones = opciones or {}
    dom = como_dominio(tau, pesos_tau)
    X_ent = np.asarray(X_ent, dtype=float)
    X_eval = X_ent if X_eval is None else np.asarray(X_eval, dtype=float)
    filas = []
    for base in bases:
        for K in Ks:
            try:
                b = construir_base(base, dom, int(K), **opciones.get(base, {}))
            except ValueError:
                continue
            R = np.abs(X_eval - b.suavizar(X_eval))
            fila = {"base": base, "K": int(K),
                    "error_l2": float(np.sqrt(np.mean(R**2 @ dom.w))),
                    "error_linf_medio": float(R.max(axis=1).mean()),
                    "error_linf_max": float(R.max()), "gcv": b.gcv(X_ent, penalizacion)}
            filas.append(fila)
    return pd.DataFrame(filas)


def representar(X, tau, i_ini: int, base: str | None = "bspline", K: int | None = None,
                candidatos=None, pesos_tau=None, opciones: dict | None = None,
                penalizacion: float = 1.0):
    """Representa las curvas en una base, con K fijo o elegido por GCV.

    Cada curva se proyecta con sus propios puntos; K sale sólo de las filas < i_ini.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    base : str o None, por defecto 'bspline'
        Base de `construir_base`; None deja X como está.
    K : int o None, por defecto None
        Número de funciones; None toma el de menor GCV.
    candidatos : iterable de int o None, por defecto None
        Valores de K a probar; None usa 1..G // 2 (los inválidos se saltan).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    opciones : dict o None, por defecto None
        Opciones de `construir_base` para esa base.
    penalizacion : float, por defecto 1.0
        Castigo del GCV a cada función: 1 es el GCV usual; menor que 1 deja entrar más funciones.

    Devuelve
    --------
    tuple[np.ndarray (T, G), dict]
        (X representada, info) con base, opciones, K, criterio (tabla de GCV o None),
        error_l2_entrenamiento y suavizador; con base=None, sólo base y K.

    Restricciones
    -------------
    - ValueError si K no es válido para la base o ningún candidato lo es.
    - Sólo usa las filas < i_ini para estimar; el resto únicamente se transforma.
    - Curvas sin NaN.
    """
    X = np.asarray(X, dtype=float)
    if base is None:
        return X.copy(), {"base": None, "K": None}
    dom = como_dominio(tau, pesos_tau)
    X_ent, G = X[:i_ini], X.shape[1]
    tabla = None
    opciones = opciones or {}
    if K is None:
        candidatos = range(1, G // 2 + 1) if candidatos is None else candidatos
        K, tabla = elegir_K(X_ent, lambda k: construir_base(base, dom, k, **opciones), candidatos,
                            penalizacion)
    b = construir_base(base, dom, int(K), **opciones)
    return b.suavizar(X), {"base": base, "opciones": opciones, "K": int(K), "criterio": tabla,
                           "error_l2_entrenamiento": b.error_l2(X_ent), "suavizador": b}


# ---------------------------------------------------------------- 4. entrenamiento

def media_semanal(X, dias) -> np.ndarray:
    """Curva media de cada día de la semana.

    Parámetros
    ----------
    X : np.ndarray (n, G)
        Curvas con que se estima, una por fila.
    dias : np.ndarray de int (n,)
        Día de la semana de cada curva, 0 = lunes.

    Devuelve
    --------
    np.ndarray (7, G)
        Una fila por día de la semana.

    Restricciones
    -------------
    - Las curvas deben cubrir los siete días de la semana (ValueError).
    """
    if np.unique(dias).size < 7:
        raise ValueError("Faltan días de la semana: no se puede estimar la media semanal.")
    return np.stack([X[dias == d].mean(axis=0) for d in range(7)])


def estacionalidad_semanal(X, unidades, i_ini: int) -> np.ndarray:
    """A cada fila, la curva media de entrenamiento de su día de la semana.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.

    Devuelve
    --------
    np.ndarray (T, G)
        Media semanal alineada con X, lista para restar.

    Restricciones
    -------------
    - `unidades` y X del mismo largo (ValueError).
    - El entrenamiento debe tener los siete días de la semana (ValueError).
    - Sólo usa las filas < i_ini para estimar; el resto únicamente se transforma.
    """
    X = np.asarray(X, dtype=float)
    dia = pd.DatetimeIndex(unidades).dayofweek.to_numpy()
    if dia.size != X.shape[0]:
        raise ValueError("unidades y X deben tener el mismo largo.")
    return media_semanal(X[:i_ini], dia[:i_ini])[dia]


class CorreccionSemanal:
    """Corrección por pliegue de la media semanal en la validación hacia adelante.

    Es el `pliegue` para modelos ajustados sobre Z = X - S, con S la media semanal de las filas <
    i_ini: `self(a)` = S - S_a, así Z + self(a) = X - S_a, la media semanal estimada sólo con las
    filas < a del bloque que empieza en a.

    Se pasa como `pliegue=` a `FARBosq`, `seleccionar_factores` y `seleccionar_canonico`; es una clase (no una función local) para que el modelo se guarde con
    pickle.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas originales, sin restar la media semanal.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.

    Atributos
    ---------
    X : np.ndarray (T, G)
        Curvas originales.
    unidades : pd.DatetimeIndex (T,)
        Fecha de cada fila.
    S : np.ndarray (T, G)
        Media semanal con todo el entrenamiento.

    Restricciones
    -------------
    - Las de `estacionalidad_semanal`.
    - El modelo debe ajustarse sobre X - S con esta misma S.
    """

    def __init__(self, X, unidades, i_ini: int):
        """Guarda las curvas y calcula la media semanal del entrenamiento.

        Parámetros
        ----------
        Los de la clase (ver `CorreccionSemanal`).

        Restricciones
        -------------
        - ValueError si `unidades` y X no tienen el mismo largo.
        """
        self.X = np.asarray(X, dtype=float)
        self.unidades = pd.DatetimeIndex(unidades)
        self.S = estacionalidad_semanal(self.X, self.unidades, i_ini)

    def __call__(self, a: int) -> np.ndarray:
        """Corrección del bloque de validación que empieza en la fila a.

        Parámetros
        ----------
        a : int
            Primera fila del bloque; sólo se usan las filas < a.

        Devuelve
        --------
        np.ndarray (T, G)
            S - S_a.

        Restricciones
        -------------
        - Las filas < a deben cubrir los siete días de la semana (ValueError).
        """
        return self.S - estacionalidad_semanal(self.X, self.unidades, int(a))


# ---------------------------------------------------------------- 5. evaluación

def evaluar_modelos(modelos: dict, X, i_ini: int, tau, horizontes=(1,),
                    nivel: float = 0.95, w: int | None = 30,
                    estacional=None, bandas=("puntual", "simultaneo"), pesos_tau=None,
                    observado=None, calibracion: str = "entrenamiento",
                    opciones_calibracion: dict | None = None, exogenas=None) -> dict:
    """Pronóstico de la prueba con cada modelo ya ajustado y sus métricas.

    Con `estacional` (T, G) los modelos se ajustaron sobre X - estacional: se pronostica esa serie
    y se le suma `estacional` antes de evaluar contra X. El pronóstico a h pasos es iterado y las
    bandas son cuantiles de los errores a cada h, según `calibracion` (`ModeloFAR.intervalos`).

    X es la curva representada: sirve para comparar modelos de una misma base. `observado`, la
    serie sin representar (c.X), es el objetivo común para comparar entre bases.

    Parámetros
    ----------
    modelos : dict[str, ModeloFAR]
        {nombre: modelo ajustado con las filas < i_ini}.
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    horizontes : iterable de int, por defecto (1,)
        Horizontes a evaluar.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    w : int o None, por defecto 30
        Largo de las ventanas móviles, en días; None no las calcula.
    estacional : array-like (T, G) o None, por defecto None
        Componente que se restó antes de ajustar.
    bandas : iterable de str, por defecto ('puntual', 'simultaneo')
        Tipos de banda: "puntual" y/o "simultaneo".
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    observado : array-like (T, G) o None, por defecto None
        Serie observada sin representar.
    calibracion : {"entrenamiento", "validacion"}, por defecto 'entrenamiento'
        Errores con que se calibran las bandas (ver `ModeloFAR.intervalos`).
    opciones_calibracion : dict o None, por defecto None
        Opciones de `ModeloFAR.residuos_validacion`: frac_val, pliegues y pliegue.
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Exógenas de los mismos días que X; sólo las usan los modelos ajustados con ellas.

    Devuelve
    --------
    dict
        Con las claves "tabla" (métricas por (modelo, h, banda)), "ventanas" (métricas en ventanas
        móviles o None), "perdidas" ({(modelo, h): ||e_t||² por día}), "pronosticos" ({(modelo, h,
        banda): (pred, li, ls)}), "obs" (X[i_ini:]) e "i_ini". Con `observado` agrega
        "tabla_observado", "perdidas_observado" y "obs_observado".

    Restricciones
    -------------
    - `estacional` y `observado` deben tener la forma de X (ValueError).
    - `estacional` debe estar estimado sólo con las filas < i_ini.
    - Con `estacional` y calibracion="validacion", pasar en `opciones_calibracion` el `pliegue`
      (`CorreccionSemanal`); si no, la media semanal de cada bloque usa días posteriores.
    - Todos los modelos deben haberse ajustado sobre la misma serie; si no, evaluar por separado y
      usar `unir_evaluaciones`.
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    S = np.zeros_like(X) if estacional is None else np.asarray(estacional, dtype=float)
    if S.shape != X.shape:
        raise ValueError("estacional debe tener la forma de X.")
    Z, s_p = X - S, S[i_ini:]
    pron = {}
    for nombre, mod in modelos.items():
        E = mod.errores_calibracion(horizontes, calibracion, **(opciones_calibracion or {}))
        for h in horizontes:
            for banda in bandas:
                pred, li, ls = pronostico_modelo(mod, Z, i_ini, h, nivel, banda, E[h], calibracion,
                                                 exogenas)
                pron[(nombre, h, banda)] = (pred + s_p, li + s_p, ls + s_p)
    return evaluar_pronosticos(pron, X, i_ini, dom, nivel, w, observado=observado)


def evaluar_pronosticos(pronosticos: dict, X, i_ini: int, tau, nivel: float = 0.95,
                        w: int | None = 30, pesos_tau=None, observado=None) -> dict:
    """Métricas de pronósticos ya hechos de los días i_ini..T-1.

    Lo usan el corte fijo y la evaluación rodante.

    Parámetros
    ----------
    pronosticos : dict
        {(modelo, h, banda): (pred, li, ls)}, cada uno (T - i_ini, G).
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    i_ini : int
        Primera fila evaluada.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    w : int o None, por defecto 30
        Largo de las ventanas móviles, en días; None no las calcula.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.
    observado : array-like (T, G) o None, por defecto None
        Serie observada sin representar.

    Devuelve
    --------
    dict
        El mismo de `evaluar_modelos`.

    Restricciones
    -------------
    - Cada pronóstico debe tener una fila por día evaluado, y `observado` la forma de X
      (ValueError).
    - `w` no puede superar los días evaluados (ValueError).
    """
    dom = como_dominio(tau, pesos_tau)
    X = np.asarray(X, dtype=float)
    obs = X[i_ini:]
    obs_o = None
    if observado is not None:
        obs_o = np.asarray(observado, dtype=float)
        if obs_o.shape != X.shape:
            raise ValueError("observado debe tener la forma de X.")
        obs_o = obs_o[i_ini:]
    filas, vent, perdidas, filas_o, perdidas_o = [], [], {}, [], {}
    for (nombre, h, banda), (pred, li, ls) in pronosticos.items():
        if pred.shape != obs.shape:
            raise ValueError(f"Pronóstico de {nombre}, h={h}: forma {pred.shape}, se esperaba {obs.shape}.")
        clave = {"modelo": nombre, "h": h, "banda": banda}
        filas.append({**clave, **evaluar(obs, pred, dom, li, ls, nivel)})
        if obs_o is not None:
            filas_o.append({**clave, **evaluar(obs_o, pred, dom, li, ls, nivel)})
        if w:
            vent.append(evaluar_ventanas(obs, pred, dom, w, li, ls, nivel=nivel).assign(**clave))
        perdidas[(nombre, h)] = (obs - pred) ** 2 @ dom.w
        if obs_o is not None:
            perdidas_o[(nombre, h)] = (obs_o - pred) ** 2 @ dom.w
    ev = {"tabla": pd.DataFrame(filas),
          "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
          "perdidas": perdidas, "pronosticos": dict(pronosticos), "obs": obs, "i_ini": i_ini}
    if obs_o is not None:
        ev.update(tabla_observado=pd.DataFrame(filas_o), perdidas_observado=perdidas_o,
                  obs_observado=obs_o)
    return ev


def unir_evaluaciones(*evs) -> dict:
    """Junta evaluaciones de la misma prueba (p. ej. con y sin `estacional`).

    Parámetros
    ----------
    *evs : dict
        Evaluaciones de `evaluar_modelos` o `evaluar_pronosticos`.

    Devuelve
    --------
    dict
        Una sola evaluación, con las tablas concatenadas y los dicts unidos.

    Restricciones
    -------------
    - Todas deben compartir la prueba, y todas o ninguna traer `observado` (ValueError).
    - Los nombres de modelo no deben repetirse: en los dicts queda el último.
    """
    if any(not np.array_equal(e["obs"], evs[0]["obs"]) for e in evs):
        raise ValueError("Las evaluaciones no comparten la prueba.")
    vent = [e["ventanas"] for e in evs if e["ventanas"] is not None]
    ev = {"tabla": pd.concat([e["tabla"] for e in evs], ignore_index=True),
          "ventanas": pd.concat(vent, ignore_index=True) if vent else None,
          "perdidas": {k: v for e in evs for k, v in e["perdidas"].items()},
          "pronosticos": {k: v for e in evs for k, v in e["pronosticos"].items()},
          "obs": evs[0]["obs"], "i_ini": evs[0]["i_ini"]}
    con_obs = ["tabla_observado" in e for e in evs]
    if any(con_obs):
        if not all(con_obs):
            raise ValueError("Todas las evaluaciones deben traer `observado`, o ninguna.")
        ev.update(tabla_observado=pd.concat([e["tabla_observado"] for e in evs], ignore_index=True),
                  perdidas_observado={k: v for e in evs for k, v in e["perdidas_observado"].items()},
                  obs_observado=evs[0]["obs_observado"])
    return ev


def unir_bases(evs: dict, tau, nivel: float = 0.95, w: int | None = None, pesos_tau=None) -> dict:
    """Junta evaluaciones hechas con distintas bases, todas contra la serie observada.

    Cada base tiene su propia curva representada, así que los errores contra ella no se comparan
    entre bases; el objetivo común es la serie observada. El resultado es una evaluación corriente,
    con `obs` la serie observada y los modelos llamados "modelo|base", que sirve para
    `resumen_por_horizonte`, `pruebas_dm`, `filtrar_dias` y los gráficos.

    Parámetros
    ----------
    evs : dict[str, dict]
        {base: evaluación}, todas hechas con `observado`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    nivel : float, por defecto 0.95
        Cobertura nominal de las bandas, en (0, 1).
    w : int o None, por defecto None
        Largo de las ventanas móviles, en días; None no las calcula.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict
        Con las claves de `evaluar_pronosticos`, sin las de `observado`.

    Restricciones
    -------------
    - ValueError si alguna no trae la serie observada, o si no comparten serie y días.
    - Para lo relativo a la persistencia hay que decir de qué base: `relativo_a="persistencia|b"`
      en `resumen_por_horizonte`.
    """
    if not evs:
        raise ValueError("No hay evaluaciones que unir.")
    for ev in evs.values():
        _contra(ev, True)
    ref = next(iter(evs.values()))
    if any(e["i_ini"] != ref["i_ini"] or not np.array_equal(e["obs_observado"], ref["obs_observado"])
           for e in evs.values()):
        raise ValueError("Las evaluaciones no comparten la serie observada.")
    pron = {(f"{m}|{base}", h, b): v for base, e in evs.items()
            for (m, h, b), v in e["pronosticos"].items()}
    ev = evaluar_pronosticos(pron, ref["obs_observado"], 0, tau, nivel, w, pesos_tau)
    ev["i_ini"] = ref["i_ini"]
    return ev


def separar_errores(ev: dict, tau, banda: str = "puntual", nivel: float = 0.95,
                    pesos_tau=None) -> pd.DataFrame:
    """Cuánto del error de cada modelo es de la base y cuánto del pronóstico.

    Aplica `fit.metricas.evaluar_separado` y `descomponer_rmse` a cada (modelo, h).

    Parámetros
    ----------
    ev : dict
        Evaluación hecha con `observado`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    banda : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Índice (h, modelo, metrica); columnas "base" (observado contra representado), "modelo"
        (representado contra pronóstico), "total" (observado contra pronóstico) y "delta" = total -
        modelo. En rmse_f, además, "prop_base" y "prop_modelo", la parte del error cuadrático total
        de cada uno; en las demás métricas son NaN.

    Restricciones
    -------------
    - ValueError si la evaluación no se hizo con la serie observada.
    - Las bandas se calibran contra la curva representada: su cobertura en "total" no incluye el
      error de la base.
    - prop_base + prop_modelo = 1 sólo si el término cruzado es nulo.
    """
    _contra(ev, True)
    dom = como_dominio(tau, pesos_tau)
    O, R, partes = ev["obs_observado"], ev["obs"], []
    for (nombre, h, b), (pred, li, ls) in ev["pronosticos"].items():
        if b != banda:
            continue
        d = evaluar_separado(O, R, pred, dom, li, ls, nivel)
        rep = descomponer_rmse(O, R, pred, dom)
        for c in ("prop_base", "prop_modelo"):
            d[c] = np.nan
            d.loc["rmse_f", c] = rep[c]
        partes.append(d.reset_index().assign(h=h, modelo_=nombre))
    if not partes:
        raise ValueError(f"No hay pronósticos con banda {banda!r}.")
    t = pd.concat(partes, ignore_index=True).set_index(["h", "modelo_", "metrica"])
    return t.rename_axis(["h", "modelo", "metrica"])


def evaluar_en_original(ev: dict, tau, transformacion: str = "log", nivel: float = 0.95,
                        w: int | None = 30, pesos_tau=None) -> dict:
    """La misma evaluación con todo devuelto a la escala original.

    Destransforma los pronósticos, las bandas, la curva representada y la serie observada, y
    vuelve a calcular las métricas en las unidades de la serie.

    Parámetros
    ----------
    ev : dict
        Evaluación en la escala del modelo.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    transformacion : {None, "log"}, por defecto 'log'
        La que se aplicó a la serie antes de modelar.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    w : int o None, por defecto 30
        Largo de las ventanas móviles, en días; None no las calcula. Se omiten si `ev` no las tiene.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict
        Con las mismas claves que `ev`, en la escala original.

    Restricciones
    -------------
    - El pronóstico puntual pasa a ser una mediana, no una media (ver `a_escala_original`).
    - La cobertura (picp) no cambia; las demás métricas quedan en las unidades de la serie y no se
      comparan con las de la escala del modelo.
    """
    inv = lambda a: None if a is None else a_escala_original(a, transformacion)
    pron = {k: tuple(inv(a) for a in v) for k, v in ev["pronosticos"].items()}
    out = evaluar_pronosticos(pron, inv(ev["obs"]), 0, tau, nivel,
                              None if ev["ventanas"] is None else w, pesos_tau,
                              inv(ev.get("obs_observado")))
    out.update({k: ev[k] for k in ("i_ini", "conservar") if k in ev})
    return out


def resumen_por_horizonte(ev: dict, metricas=("rmse_f", "mae_f", "winkler", "picp", "mpiw"),
                          banda: str = "puntual", relativo_a: str | None = "persistencia",
                          relativas=("rmse_f", "winkler"), tabla: str = "tabla") -> pd.DataFrame:
    """Métricas por (h, modelo) en una banda, con algunas relativas a una referencia.

    Las `relativas` se dividen por las de `relativo_a` en el mismo h (< 1: mejor que esa
    referencia), con el mismo denominador para todos los modelos (con y sin _dsem).

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_modelos` o `evaluar_pronosticos`.
    metricas : iterable de str, por defecto ('rmse_f', 'mae_f', 'winkler', 'picp', 'mpiw')
        Métricas a mostrar.
    banda : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    relativo_a : str o None, por defecto 'persistencia'
        Modelo de referencia; None no agrega columnas relativas.
    relativas : iterable de str, por defecto ('rmse_f', 'winkler')
        Métricas que se expresan como cociente.
    tabla : {"tabla", "tabla_observado"}, por defecto 'tabla'
        Contra la curva representada o contra la serie observada.

    Devuelve
    --------
    pd.DataFrame
        Índice (h, modelo); columnas `metricas` y `<metrica>/<relativo_a>`.

    Restricciones
    -------------
    - `relativas` debe estar contenido en `metricas` (KeyError).
    - Si falta la referencia en algún h, el cociente queda NaN.
    - "tabla_observado" sólo existe si se evaluó con `observado`.
    """
    t = ev[tabla][ev[tabla]["banda"] == banda]
    r = t.set_index(["h", "modelo"])[list(metricas)].sort_index()
    if relativo_a is not None:
        ref = t.set_index(["modelo", "h"])[list(relativas)]
        claves = [(relativo_a, h) for h, _ in r.index]
        for m in relativas:
            r[f"{m}/{relativo_a}"] = r[m].to_numpy() / ref[m].reindex(claves).to_numpy()
    return r


def _contra(ev: dict, observado: bool) -> tuple[pd.DataFrame, dict]:
    """Tabla y pérdidas de una evaluación contra uno de sus dos objetivos.

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_modelos` o `evaluar_pronosticos`.
    observado : bool
        False, la curva representada; True, la serie observada.

    Devuelve
    --------
    tuple[pd.DataFrame, dict]
        (tabla de métricas, {(modelo, h): pérdida por día}).

    Restricciones
    -------------
    - ValueError con `observado` si la evaluación no se hizo con la serie observada.
    """
    if not observado:
        return ev["tabla"], ev["perdidas"]
    if "tabla_observado" not in ev:
        raise ValueError("La evaluación no tiene la serie observada: evaluar con `observado=`.")
    return ev["tabla_observado"], ev["perdidas_observado"]


def pruebas_dm(ev: dict, modelo: str, rivales=None, nucleo: str = "uniforme",
               observado: bool = False) -> pd.DataFrame:
    """Diebold-Mariano (HLN) de un modelo contra cada rival, por h, sobre ||e_t||².

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_modelos` o `evaluar_pronosticos`.
    modelo : str
        Modelo de interés.
    rivales : iterable de str o None, por defecto None
        Rivales; None usa todos los demás.
    nucleo : {"uniforme", "bartlett"}, por defecto 'uniforme'
        Núcleo de la varianza en Diebold-Mariano.
    observado : bool, por defecto False
        False usa los errores contra la curva representada (comparar modelos de una base); True,
        contra la serie observada.

    Devuelve
    --------
    pd.DataFrame
        Una fila por (h, rival): n, dm, p_valor y perdida_rel = media(modelo) / media(rival) - 1.
        dm < 0: `modelo` tiene menor pérdida.

    Restricciones
    -------------
    - Las pérdidas deben ser de días consecutivos (ver `diebold_mariano`).
    - No corrige los p-valores por comparaciones múltiples.
    - Un modelo o rival que no está en `ev` se omite sin aviso.
    - ValueError con `observado` si la evaluación no se hizo con la serie observada.
    """
    P = _contra(ev, observado)[1]
    filas = []
    for (nom, h), L in P.items():
        if nom != modelo:
            continue
        for (riv, h2), L2 in P.items():
            if riv == modelo or h2 != h or (rivales is not None and riv not in rivales):
                continue
            est, p = diebold_mariano(L, L2, h, nucleo)
            filas.append({"modelo": modelo, "h": h, "rival": riv, "n": L.size, "dm": est,
                          "p_valor": p, "perdida_rel": float(L.mean() / L2.mean() - 1)})
    return pd.DataFrame(filas)


def tabla_metricas(evs: dict, tau, referencia: str = "persistencia", nivel: float = 0.95,
                   banda: str = "puntual", pesos_tau=None) -> pd.DataFrame:
    """Métricas de todos los modelos en todas las bases, con el error separado en base y modelo.

    El error total es contra la serie observada, igual para todas las bases. Se reparte en el de la
    base (observada contra representada) y el del modelo (representada contra pronóstico).

    Parámetros
    ----------
    evs : dict[str, dict]
        {base: evaluación}, todas hechas con `observado`.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    referencia : str, por defecto "persistencia"
        Modelo por el que se divide el error total, con la primera base.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    banda : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Índice (h, modelo, base); columnas error_base, error_modelo y error_total (RMSE_F), pct_base
        (% del error cuadrático total que es de la base), relativo (error_total sobre el de la
        referencia); contra la observada, mae, linf_medio y linf_max; picp (contra la representada),
        picp_observado, picp_simultaneo (días enteros de la curva representada dentro de la banda
        simultánea; NaN si no se evaluó), mpiw y, contra la observada, los tres Winkler.

    Restricciones
    -------------
    - ValueError si alguna evaluación no trae la serie observada.
    - Los errores no se suman; sus cuadrados sí: total² = base² + modelo², si la base proyecta con
      los pesos de la métrica (ver `descomponer_rmse`).
    """
    partes = []
    for base, ev in evs.items():
        s = separar_errores(ev, tau, banda, nivel, pesos_tau)
        e, c = s.xs("rmse_f", level="metrica"), s.xs("picp", level="metrica")
        q = ev["tabla"]
        simultanea = q[q["banda"] == "simultaneo"].set_index(["h", "modelo"])["picp_simultaneo"]
        partes.append(pd.DataFrame({
            "error_base": e["base"], "error_modelo": e["modelo"], "error_total": e["total"],
            "pct_base": 100 * e["prop_base"], "mae": s.xs("mae_f", level="metrica")["total"],
            **{m: s.xs(m, level="metrica")["total"] for m in ("linf_medio", "linf_max")},
            "picp": c["modelo"], "picp_observado": c["total"],
            "picp_simultaneo": simultanea.reindex(c.index),
            **{m: s.xs(m, level="metrica")["total"] for m in
               ("mpiw", "winkler", "winkler_max_medio", "winkler_max_glob")},
        }).astype(float).assign(base=base))
    t = pd.concat(partes).set_index("base", append=True)
    ref = t["error_total"].xs((referencia, next(iter(evs))), level=("modelo", "base"))
    t.insert(4, "relativo", t["error_total"] / ref.reindex(t.index.get_level_values("h")).to_numpy())
    return t


def mejores_por_validacion(modelos: dict, representadas: dict, observado, n: int, tau, grupos: dict,
                           pesos_tau=None) -> pd.DataFrame:
    """El mejor modelo y base de cada grupo, elegido sólo con el entrenamiento.

    El error de validación de cada modelo es contra la curva de su base, y no se compara entre
    bases. Se le agrega el error de la base en los mismos días: error_val² = modelo² + base².

    Parámetros
    ----------
    modelos : dict[str, dict]
        {base: {nombre: modelo ajustado con las primeras n filas}}.
    representadas : dict[str, np.ndarray (T, G)]
        {base: curvas representadas}.
    observado : array-like (T, G)
        Serie observada sin representar.
    n : int
        Número de curvas de entrenamiento.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    grupos : dict[str, iterable de str]
        {grupo: nombres de los modelos que compiten en él}.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Índice grupo; columnas modelo, base, nombre ("modelo|base"), val_base, val_modelo y val_total.

    Restricciones
    -------------
    - Los modelos deben tener `seleccion_`, y todos la misma validación (ValueError): con días o
      horizontes distintos, los errores no se comparan.
    - Un nombre que no está en `modelos` se omite; un grupo sin modelos da ValueError.
    """
    dom, O = como_dominio(tau, pesos_tau), np.asarray(observado, dtype=float)
    filas, validaciones = [], []
    for grupo, nombres in grupos.items():
        candidatos = []
        for base, ms in modelos.items():
            for nombre in (m for m in nombres if m in ms):
                sel = ms[nombre].seleccion_
                validaciones.append(sel.validacion)
                a = bloques_de_validacion(n, sel.validacion["frac_val"], sel.validacion["pliegues"])[0][0]
                eb = rmse_f(O[a:n], representadas[base][a:n], dom)
                candidatos.append({"grupo": grupo, "modelo": nombre, "base": base,
                                   "nombre": f"{nombre}|{base}", "val_base": eb,
                                   "val_modelo": sel.rmse_val,
                                   "val_total": float(np.hypot(eb, sel.rmse_val))})
        if not candidatos:
            raise ValueError(f"No hay modelos del grupo {grupo!r}.")
        filas.append(min(candidatos, key=lambda c: c["val_total"]))
    if any(v != validaciones[0] for v in validaciones):
        raise ValueError("Los modelos no se eligieron con la misma validación.")
    return pd.DataFrame(filas).set_index("grupo")


def describir_modelo(modelo, base: str | None = None, K: int | None = None) -> str:
    """Especificación de un modelo ajustado, en palabras y leída del propio modelo.

    P. ej. "FARX de Bosq, rezagos 1 a 7, con día de la semana, 15 componentes, base Fourier (K = 15)".

    Parámetros
    ----------
    modelo : ModeloFAR
        Modelo ya ajustado.
    base : str o None, por defecto None
        Base de las curvas con que se ajustó; None no la escribe.
    K : int o None, por defecto None
        Funciones de esa base.

    Devuelve
    --------
    str
        Método, rezagos u órdenes, exógenas, componentes y base.

    Restricciones
    -------------
    - Las exógenas se nombran por grupo si vienen de `exogenas_calendario`; si no, una por una.
    """
    exo = list(getattr(modelo, "nombres_exogenas_", None) or [])
    grupos = {"día de la semana": [v for v in exo if v in DIAS_EXOGENAS],
              "mes": [v for v in exo if v.startswith("mes_")], "feriados": [v for v in exo if v == "feriado"]}
    sueltas = [v for v in exo if not any(v in g for g in grupos.values())]
    con = [g for g, v in grupos.items() if v] + sueltas
    if hasattr(modelo, "estacion"):
        e = modelo.estacion
        partes = ["Persistencia, repite " + ("el día anterior" if e == 1 else f"el valor de hace {e} días")]
    elif hasattr(modelo, "estacional"):
        P, D, Q, s = modelo.estacional
        partes = [f"SARIMA{'X' if exo else ''} funcional {tuple(modelo.orden)}({P}, {D}, {Q})[{s}]",
                  "operadores " + {"completo": "completos", "diagonal": "diagonales"}[modelo.operadores]]
    else:
        metodo = {"FARBosq": "de Bosq", "FactoresPredictivos": "KO (Kargin-Onatski)",
                  "FARCanonico": "CCA (correlación canónica)"}.get(type(modelo).__name__, type(modelo).__name__)
        r = [int(i) for i in modelo.rezagos_]
        rezagos = (f"rezago {r[0]}" if len(r) == 1 else f"rezagos {r[0]} a {r[-1]}"
                   if len(r) > 2 and r == list(range(r[0], r[-1] + 1)) else "rezagos " + ", ".join(map(str, r)))
        partes = [f"FAR{'X' if exo else ''} {metodo}", rezagos]
    if con:
        partes.append("con " + " y ".join(con))
    if not hasattr(modelo, "estacion"):
        partes.append(f"{modelo.d_} componente" + ("s" if modelo.d_ != 1 else ""))
    if base is not None:
        partes.append(f"base {NOMBRES_BASES.get(base, base)}" + (f" (K = {K})" if K is not None else ""))
    return ", ".join(partes)


def elegir_principales(seleccion: pd.DataFrame, margen: float = 0.0) -> tuple[dict, str]:
    """Modelo principal por familia y global, según la validación.

    Desempata por parsimonia: entre los candidatos con rmse_val <= mínimo * (1 + `margen`) gana el
    de menos rezagos y, a igual número, el de menor d.

    Parámetros
    ----------
    seleccion : pd.DataFrame
        Columnas modelo, familia, rezagos (lista o su texto), d y rmse_val.
    margen : float, por defecto 0.0
        Tolerancia relativa sobre el mínimo, >= 0.

    Devuelve
    --------
    tuple[dict, str]
        ({familia: modelo}, modelo global).

    Restricciones
    -------------
    - rmse_val debe venir de la validación, nunca de la prueba.
    - Al menos un rmse_val no NaN por familia; si no, IndexError.
    """
    t = seleccion.copy()
    t["_n_rez"] = [len(r) if isinstance(r, (list, tuple)) else len(str(r).strip("[]").split(","))
                   for r in t["rezagos"]]

    def mejor(g):
        """Mejor modelo de un grupo, con el desempate por parsimonia.

        Parámetros
        ----------
        g : pd.DataFrame
            Filas de `seleccion` de una familia, o todas.

        Devuelve
        --------
        str
            Nombre del modelo elegido.

        Restricciones
        -------------
        - El grupo debe tener al menos un rmse_val no NaN.
        """
        g = g[g["rmse_val"] <= g["rmse_val"].min() * (1 + margen)]
        return g.sort_values(["_n_rez", "d", "rmse_val"], kind="stable")["modelo"].iloc[0]

    return {f: mejor(g) for f, g in t.groupby("familia")}, mejor(t)


def filtrar_dias(ev: dict, conservar, tau, nivel: float = 0.95, pesos_tau=None) -> dict:
    """Evaluación recortada a los días que se quieren conservar.

    Es para la sensibilidad sin días atípicos (p. ej. feriados): recorta tablas, pérdidas y
    pronósticos, sin ventanas.

    Parámetros
    ----------
    ev : dict
        Evaluación que devuelve `evaluar_modelos` o `evaluar_pronosticos`.
    conservar : array-like de bool
        Un valor por fila de `ev["obs"]`; True conserva el día.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    nivel : float, por defecto 0.95
        Cobertura nominal de la banda, en (0, 1).
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    dict
        La misma estructura de `ev`, con "ventanas" en None y la máscara en "conservar".

    Restricciones
    -------------
    - `conservar` debe tener un valor por día evaluado (ValueError) y al menos un True.
    - Las pruebas sobre días no consecutivos son aproximadas.
    """
    dom = como_dominio(tau, pesos_tau)
    c = np.asarray(conservar, dtype=bool)
    if c.shape != (ev["obs"].shape[0],):
        raise ValueError("conservar debe tener un valor por día evaluado.")
    corte = lambda a: None if a is None else a[c]
    pron = {k: tuple(corte(a) for a in v) for k, v in ev["pronosticos"].items()}
    obs = ev["obs"][c]
    out = {"tabla": pd.DataFrame([{"modelo": n, "h": h, "banda": b,
                                    **evaluar(obs, p, dom, li, ls, nivel)}
                                   for (n, h, b), (p, li, ls) in pron.items()]),
           "ventanas": None, "perdidas": {k: v[c] for k, v in ev["perdidas"].items()},
           "pronosticos": pron, "obs": obs, "i_ini": ev["i_ini"], "conservar": c}
    if "obs_observado" in ev:
        oo = ev["obs_observado"][c]
        out.update(obs_observado=oo,
                   perdidas_observado={k: v[c] for k, v in ev["perdidas_observado"].items()},
                   tabla_observado=pd.DataFrame([{"modelo": n, "h": h, "banda": b,
                                                  **evaluar(oo, p, dom, li, ls, nivel)}
                                                 for (n, h, b), (p, li, ls) in pron.items()]))
    return out


def ljung_box_residuos(E, tau, rezagos=(7, 14), pesos_tau=None) -> pd.DataFrame:
    """Ljung-Box sobre tres resúmenes escalares de los residuos.

    El nivel ∫e_t (dinámica lineal no capturada), la norma ||e_t|| y su cuadrado
    (heterocedasticidad).

    Parámetros
    ----------
    E : array-like (n, G)
        Residuos en orden temporal.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    rezagos : iterable de int, por defecto (7, 14)
        Números de autocorrelaciones a probar.
    pesos_tau : array-like (G,) o None, por defecto None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Devuelve
    --------
    pd.DataFrame
        Una fila por (serie, rezagos): Q y p_valor.

    Restricciones
    -------------
    - 1 <= rezagos < n (ValueError) y residuos sin NaN.
    - Son pruebas sobre resúmenes: no detectan dependencia que sólo cambia la forma.
    """
    dom = como_dominio(tau, pesos_tau)
    E = np.asarray(E, dtype=float)
    norma2 = E**2 @ dom.w
    series = {"nivel": E @ dom.w, "norma": np.sqrt(norma2), "norma2": norma2}
    filas = []
    for nombre, x in series.items():
        for k in rezagos:
            Q, p = ljung_box(x, int(k))
            filas.append({"serie": nombre, "rezagos": int(k), "Q": Q, "p_valor": p})
    return pd.DataFrame(filas)
