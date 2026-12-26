"""Gráficos de los notebooks por metodología (secciones 1 a 4).

Los de evaluación reciben el dict de `pipelines.etapas.evaluar_modelos`; `unidades` son las
fechas de todas las filas (la prueba empieza en ev["i_ini"]).

Funciones
---------
- `curvas_y_nivel(X, tau, unidades, i_ini, ...)`: dibuja curvas al azar de entrenamiento y prueba,
  y el nivel de la serie en el tiempo.
- `perfil_semanal(X, tau, unidades, i_ini, ...)`: dibuja la curva media de entrenamiento de cada
  día de la semana.
- `error_por_K(tabla, ...)`: dibuja el error de reconstrucción contra K, una línea por base.
- `funciones_base(base, ...)`: dibuja las funciones de la base evaluadas en la grilla.
- `reconstruccion_dias(X, Xs, tau, unidades, i_ini, ...)`: dibuja la reconstrucción de tres días de
  prueba: error mediano, el peor y uno imputado.
- `serie_funcional(X, Xs, tau, unidades, ...)`: dibuja la serie como curvas: días seguidos y todas
  las curvas juntas, coloreadas por fecha.
- `nucleo(modelo, ...)`: dibuja el núcleo ψ(τ, s) de un rezago.
- `mapa_metricas(tabla, orden, ...)`: dibuja una métrica de todos los modelos en todas las bases, un
  panel por h.
- `error_base_y_modelo(tabla, orden, h, ...)`: dibuja el error cuadrático repartido entre la base y
  el modelo, un panel por base.
- `pronostico_en_secuencia(ev, modelo, unidades, tau, ...)`: dibuja días de prueba seguidos:
  observado, pronóstico y banda.
- `serie_de_metricas(tabla, metricas, ...)`: dibuja cada métrica en ventanas móviles como serie de
  tiempo, un panel por métrica.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, DateFormatter, YearLocator, date2num
from matplotlib.ticker import MaxNLocator

from ..utils.quadrature import pesos_normalizados

__all__ = ["curvas_y_nivel", "perfil_semanal", "error_por_K", "funciones_base",
           "reconstruccion_dias", "serie_funcional", "nucleo", "mapa_metricas",
           "error_base_y_modelo", "pronostico_en_secuencia", "serie_de_metricas"]

# azul: mejor que el centro; rojo: peor
_MAPA = LinearSegmentedColormap.from_list("azul_gris_rojo", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#b32425"])
DIAS = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")


def curvas_y_nivel(X, tau, unidades, i_ini: int, incompleto=None, n_muestra: int = 40,
                   semilla: int = 0, axes=None):
    """Curvas al azar de entrenamiento y prueba, y nivel de la serie en el tiempo.

    Izquierda: curvas al azar de cada parte con sus medias. Derecha: nivel ∫X_t en el tiempo, con
    la prueba sombreada y los días incompletos marcados.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    incompleto : array-like de bool (T,) o None, por defecto None
        Días con puntos imputados, que se marcan.
    n_muestra : int, por defecto 40
        Curvas al azar de cada parte.
    semilla : int, por defecto 0
        Semilla del muestreo.
    axes : arreglo de 2 Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - 0 < i_ini < T.
    - No valida las formas: los errores de dimensión los da matplotlib o NumPy.
    """
    X, u = np.asarray(X, float), pd.DatetimeIndex(unidades)
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(14, 3.8))[1]
    rng = np.random.default_rng(semilla)
    for (a, b), c, nom in (((0, i_ini), "C0", "entrenamiento"), ((i_ini, len(X)), "C1", "prueba")):
        filas = rng.choice(np.arange(a, b), size=min(n_muestra, b - a), replace=False)
        axes[0].plot(tau, X[filas].T, c=c, lw=0.4, alpha=0.35)
        axes[0].plot(tau, X[a:b].mean(axis=0), c=c, lw=2, label=f"media de {nom}")
    axes[0].set(xlabel="τ", title="curvas al azar y medias")
    axes[0].legend(fontsize=8)
    nivel = X @ pesos_normalizados(tau)
    axes[1].plot(u, nivel, lw=0.6, c="k")
    axes[1].axvspan(u[i_ini], u[-1], color="C1", alpha=0.12, label="prueba")
    if incompleto is not None and np.any(incompleto):
        inc = np.asarray(incompleto, bool)
        axes[1].plot(u[inc], nivel[inc], "x", c="C3", ms=5, label=f"incompletos ({inc.sum()})")
    axes[1].set_title("nivel ∫X_t(τ)dτ")
    axes[1].legend(fontsize=8)
    return axes


def perfil_semanal(X, tau, unidades, i_ini: int, ax=None):
    """Curva media de entrenamiento de cada día de la semana (la que resta `_dsem`).

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    tau : array-like (G,)
        Grilla de τ para el eje.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Los días de la semana sin datos se omiten.
    - Usa sólo las filas < i_ini.
    """
    X, dia = np.asarray(X, float)[:i_ini], pd.DatetimeIndex(unidades)[:i_ini].dayofweek
    ax = ax or plt.subplots(figsize=(6, 3.8))[1]
    colores = plt.cm.viridis(np.linspace(0, 0.9, 7))
    for d in range(7):
        if np.any(dia == d):
            ax.plot(tau, X[dia == d].mean(axis=0), c=colores[d], lw=1.4, label=DIAS[d])
    ax.set(xlabel="τ", title="media de entrenamiento por día de la semana")
    ax.legend(fontsize=8, ncol=2)
    return ax


def error_por_K(tabla: pd.DataFrame, columna: str = "error_l2", ax=None):
    """Error de reconstrucción contra K, una línea por base.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La de `pipelines.etapas.comparar_bases`.
    columna : str, por defecto 'error_l2'
        Columna a graficar: "error_l2", "error_linf_medio", "error_linf_max" o "gcv".
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Eje y en escala log: los valores deben ser positivos.
    - KeyError si `columna` no existe.
    """
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    for base, t in tabla.groupby("base", sort=False):
        ax.plot(t["K"], t[columna], "o-", ms=3, label=base)
    ax.set(xlabel="K (coeficientes por curva)", ylabel=columna, yscale="log",
           title=f"reconstrucción: {columna}")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))        # K es entero
    ax.legend(fontsize=8)
    return ax


def funciones_base(base, n_max: int = 30, ax=None):
    """Funciones de la base evaluadas en la grilla.

    Parámetros
    ----------
    base : Suavizador
        Base ya construida.
    n_max : int, por defecto 30
        Número máximo de funciones a dibujar, desde la primera.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - `base` debe exponer `Phi`, `tau`, `K` y `nombre`.
    """
    Phi = base.Phi[:, :n_max]
    ax = ax or plt.subplots(figsize=(7, 3.8))[1]
    ax.plot(base.tau, Phi, lw=1)
    ax.axhline(0, c="gray", lw=0.5)
    extra = f", primeras {n_max}" if base.K > n_max else ""
    ax.set(xlabel="τ", title=f"funciones de la base {base.nombre} (K = {base.K}{extra})")
    return ax


def reconstruccion_dias(X, Xs, tau, unidades, i_ini: int, incompleto=None, axes=None):
    """Reconstrucción de tres días de prueba: error mediano, el peor y uno imputado.

    El error es el L2 de reconstrucción; el día con puntos imputados aparece sólo si hay alguno.
    Puntos = curva; línea = representación.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas en orden temporal, una por fila.
    Xs : array-like (T, G)
        Las mismas curvas, representadas en la base.
    tau : array-like (G,)
        Grilla de τ para el eje.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    i_ini : int
        Primera fila de prueba; el entrenamiento son las filas < i_ini.
    incompleto : array-like de bool (T,) o None, por defecto None
        Días con puntos imputados, que se marcan.
    axes : arreglo de Axes o None, por defecto None
        Hasta 3 ejes; None crea una figura nueva.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - X y Xs deben tener la misma forma, sin NaN.
    - Con menos ejes que días, los que sobran no se dibujan.
    """
    X, Xs, u = np.asarray(X, float), np.asarray(Xs, float), pd.DatetimeIndex(unidades)
    e = np.sqrt((X[i_ini:] - Xs[i_ini:]) ** 2 @ pesos_normalizados(tau))
    orden = np.argsort(e)
    filas = {"mediano": orden[len(e) // 2], "peor": orden[-1]}
    if incompleto is not None and np.any(np.asarray(incompleto, bool)[i_ini:]):
        inc = np.flatnonzero(np.asarray(incompleto, bool)[i_ini:])
        filas["imputado (peor)"] = inc[np.argmax(e[inc])]
    axes = axes if axes is not None else plt.subplots(1, len(filas), figsize=(5 * len(filas), 3.6))[1]
    for ax, (nom, j) in zip(np.atleast_1d(axes), filas.items()):
        ax.plot(tau, X[i_ini + j], "o", ms=3, c="k", label="curva")
        ax.plot(tau, Xs[i_ini + j], c="C3", lw=1.6, label="representación")
        ax.set(xlabel="τ", title=f"{nom}: {u[i_ini + j]:%Y-%m-%d}, L2 = {e[j]:.3g}")
        ax.legend(fontsize=8)
    return axes


def serie_funcional(X, Xs, tau, unidades, desde=0, dias: int = 7, axes=None):
    """La serie como dato funcional: una curva por día.

    Izquierda: días seguidos en el tiempo, con los datos (puntos) y la curva de cada día (línea).
    Derecha: todas las curvas sobre el mismo día, coloreadas por fecha.

    Parámetros
    ----------
    X : array-like (T, G)
        Datos observados en orden temporal, un día por fila.
    Xs : array-like (T, G)
        Las mismas curvas, representadas en la base.
    tau : array-like (G,)
        Grilla de τ para el eje.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    desde : int o fecha, por defecto 0
        Primer día del panel izquierdo: su posición, o la fecha.
    dias : int, por defecto 7
        Días del panel izquierdo.
    axes : arreglo de 2 Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - `desde` debe caer dentro de las fechas (ValueError).
    - X y Xs deben tener la misma forma.
    """
    X, Xs, u = np.asarray(X, float), np.asarray(Xs, float), pd.DatetimeIndex(unidades)
    a = int(desde) if isinstance(desde, (int, np.integer)) else int(u.searchsorted(pd.Timestamp(desde)))
    if not 0 <= a < len(u):
        raise ValueError(f"desde = {desde} está fuera de {u[0]:%Y-%m-%d} .. {u[-1]:%Y-%m-%d}.")
    axes = axes if axes is not None else plt.subplots(1, 2, figsize=(14, 3.8), width_ratios=(2, 1),
                                                      layout="constrained")[1]
    G = X.shape[1]
    paso = pd.to_timedelta(np.arange(G) / G, unit="D")
    for j in range(a, min(a + dias, len(u))):
        axes[0].axvline(u[j], c="0.85", lw=0.8)
        axes[0].plot(u[j] + paso, X[j], ".", c="k", ms=4 if G < 100 else 1.5,
                     label="datos" if j == a else None)
        axes[0].plot(u[j] + paso, Xs[j], c="C3", lw=1.6, label="curva de cada día" if j == a else None)
    axes[0].xaxis.set_major_formatter(ConciseDateFormatter(axes[0].xaxis.get_major_locator()))
    axes[0].set_title("días seguidos: una curva por día")
    axes[0].legend(fontsize=8)
    orden = np.random.default_rng(0).permutation(len(Xs))      # al azar: ninguna época tapa a otra
    lineas = LineCollection([np.column_stack([tau, x]) for x in Xs[orden]], array=date2num(u[orden]),
                            cmap="viridis", lw=0.4, alpha=0.5)
    axes[1].add_collection(lineas)
    axes[1].autoscale()
    axes[1].set(xlabel="τ", title=f"las {len(Xs)} curvas juntas, por fecha")
    barra = axes[1].figure.colorbar(lineas, ax=axes[1], ticks=YearLocator(), format=DateFormatter("%Y"))
    barra.solids.set_alpha(1)
    return axes


def nucleo(modelo, rezago: int | None = None, ax=None, titulo: str | None = None,
           ponderar: bool = False):
    """Núcleo ψ(τ, s) del rezago: fila τ (curva pronosticada), columna s (curva de hoy).

    Con `ponderar`, ψ(τ, s) w(s) / w̄: el peso de X(s) en el pronóstico por paso medio de la
    grilla. En los estimadores en la grilla (KO, CCA) ese peso es suave y ψ sale doble en las
    columnas de los bordes, donde el peso trapezoidal es la mitad.

    Parámetros
    ----------
    modelo : ModeloFAR
        Modelo FAR ajustado.
    rezago : int o None, por defecto None
        Rezago a dibujar; None usa el primero.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    titulo : str o None, por defecto None
        Título; None usa el propio.
    ponderar : bool, por defecto False
        True multiplica por el peso relativo de cuadratura.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - No sirve para la persistencia, que no tiene núcleo (NotImplementedError).
    - La escala de color es simétrica y propia de cada gráfico.
    """
    P = modelo.nucleo(rezago)
    if ponderar:
        P = P * modelo.w / modelo.w.mean()
    tau = modelo.tau
    ax = ax or plt.subplots(figsize=(4.6, 4))[1]
    v = np.abs(P).max() or 1.0
    im = ax.imshow(P, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto",
                   extent=(tau[0], tau[-1], tau[0], tau[-1]))
    ax.figure.colorbar(im, ax=ax, shrink=0.85)
    nombre = "ψ(τ, s) w(s)/w̄" if ponderar else "ψ(τ, s)"
    ax.set(xlabel="s (hoy)", ylabel="τ (pronóstico)",
           title=titulo or f"{nombre}, rezago {rezago or modelo.rezagos_[0]}")
    return ax


def _filas_por_grupo(ax, orden: dict, y, rotular: bool = True):
    """Rotula las filas: el enfoque en cada una y el modelo, en negrita, junto a su grupo.

    Parámetros
    ----------
    ax : matplotlib.axes.Axes
        Ejes con una fila por modelo.
    orden : dict[str, dict[str, str]]
        {modelo: {enfoque: nombre en la tabla}}.
    y : array-like
        Altura de cada fila, en el orden de `orden`.
    rotular : bool, por defecto True
        False sólo fija las marcas (paneles que comparten el eje).

    Restricciones
    -------------
    - `y` debe tener un valor por nombre de `orden`.
    """
    ax.set_yticks(y, [enfoque for g in orden.values() for enfoque in g])
    k = 0
    for modelo, g in orden.items():
        if rotular:
            ax.annotate(modelo, (0, np.mean(y[k:k + len(g)])), (-52, 0), xycoords=("axes fraction", "data"),
                        textcoords="offset points", ha="right", va="center", fontweight="bold")
        k += len(g)


def mapa_metricas(tabla: pd.DataFrame, orden: dict, metrica: str = "relativo", centro: float = 1.0,
                  amplitud: float = 0.5, menor_es_mejor: bool = True, axes=None,
                  relativo_a: str | None = None, decimales: int = 4):
    """Una métrica de todos los modelos (filas) en todas las bases (columnas), un panel por h.

    Azul es mejor que `centro` y rojo es peor; el mejor valor de cada panel va en negrita.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La de `pipelines.etapas.tabla_metricas`.
    orden : dict[str, dict[str, str]]
        {modelo: {enfoque: nombre en la tabla}}, de arriba abajo, p. ej. {"FAR": {"clásico": "FAR",
        "KO": "FAR KO"}}; una línea separa los modelos.
    metrica : str, por defecto "relativo"
        Columna de `tabla`.
    centro : float, por defecto 1.0
        Valor neutro (gris): 1 en "relativo", el nivel de la banda en "picp".
    amplitud : float, por defecto 0.5
        Distancia al centro donde el color llega al máximo.
    menor_es_mejor : bool, por defecto True
        False: lo mejor es lo más cercano a `centro` y lo que queda por debajo va en rojo.
    axes : arreglo de Axes o None, por defecto None
        Un eje por horizonte; None crea una figura nueva.
    relativo_a : str o None, por defecto None
        Por qué se divide la métrica en cada panel: el valor de ese modelo de la tabla, con la
        primera base; "mejor", el menor del panel; None no la divide.
    decimales : int, por defecto 4
        Decimales de cada número.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - KeyError si un nombre de `orden` no está en la tabla.
    - Pasado `amplitud` el color ya no cambia: ahí hay que leer el número.
    """
    filas = [m for g in orden.values() for m in g.values()]
    hs, bases = tabla.index.unique("h"), list(tabla.index.unique("base"))
    if axes is None:
        axes = plt.subplots(1, len(hs), figsize=(4.6 * len(hs), 0.8 + 0.34 * len(filas)), sharey=True,
                            squeeze=False, layout="constrained")[1][0]
    for k, (ax, h) in enumerate(zip(axes, hs)):
        T = tabla[metrica].xs(h, level="h").unstack("base")
        A = T.loc[filas, bases].to_numpy()
        if relativo_a:
            A = A / (np.nanmin(A) if relativo_a == "mejor" else T.loc[relativo_a, bases[0]])
        D = (A - centro) / amplitud * (1 if menor_es_mejor else -1)
        ax.imshow(D, cmap=_MAPA, vmin=-1, vmax=1, aspect="auto")
        mejor = np.nanmin(A if menor_es_mejor else np.abs(A - centro))
        for (i, j), v in np.ndenumerate(A):
            es = np.isclose(v if menor_es_mejor else abs(v - centro), mejor)
            ax.text(j, i, f"{v:.{decimales}f}", ha="center", va="center", fontsize=9,
                    color="w" if abs(D[i, j]) > 0.6 else "k", fontweight="bold" if es else "normal")
        for corte in np.cumsum([len(g) for g in orden.values()])[:-1]:
            ax.axhline(corte - 0.5, c="w", lw=4)
        ax.set_xticks(range(len(bases)), bases)
        _filas_por_grupo(ax, orden, np.arange(len(filas)), k == 0)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"a {h} día" + ("s" if h > 1 else ""))
    return axes


def error_base_y_modelo(tabla: pd.DataFrame, orden: dict, h: int = 1, limite: float = 1.2, axes=None,
                        etiquetas: dict | None = None):
    """Cuánto del error pone la base y cuánto el modelo: una fila por modelo y un panel por base.

    La barra es el error cuadrático total dividido por el de la referencia de la tabla. A su lado van,
    para la base y para el modelo, su RMSE y su porcentaje del error cuadrático, y el RMSE total; el
    menor total del panel, en negrita.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La de `pipelines.etapas.tabla_metricas`.
    orden : dict[str, dict[str, str]]
        {modelo: {enfoque: nombre en la tabla}}, de arriba abajo; un espacio separa los modelos.
    h : int, por defecto 1
        Horizonte que se dibuja.
    limite : float, por defecto 1.2
        Largo máximo del eje; una barra más larga se corta y se anota hasta dónde llega.
    axes : arreglo de Axes o None, por defecto None
        Un eje por base; None crea una figura nueva.
    etiquetas : dict[str, str] o None, por defecto None
        {"modelo|base": texto de `pipelines.etapas.describir_modelo`}; lo que dice de la base pasa al
        título del panel. None usa los nombres de la tabla.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - KeyError si `h` o un nombre de `orden` no está en la tabla.
    - Se suman los cuadrados, no los RMSE: total² = base² + modelo². Los porcentajes son de cuadrados.
    """
    filas = [m for g in orden.values() for m in g.values()]
    y = np.arange(len(filas)) + 0.5 * np.repeat(np.arange(len(orden)), [len(g) for g in orden.values()])
    bases = list(tabla.index.unique("base"))
    if axes is None:
        axes = plt.subplots(len(bases), 1, figsize=(17, len(bases) * (1 + 0.29 * len(filas))),
                            squeeze=False, layout="constrained")[1][:, 0]
    for ax, base in zip(axes, bases):
        t = tabla.xs((h, base), level=("h", "base")).loc[filas]
        total = t["relativo"].to_numpy() ** 2
        de_base = total * t["pct_base"].to_numpy() / 100
        visible = np.minimum(de_base, limite)
        ax.barh(y, visible, 0.74, color="#f47230", label="base")
        ax.barh(y, np.minimum(total, limite) - visible, 0.74, left=visible, color="#257de0", label="modelo")
        ax.axvline(1, c="k", ls="--", lw=0.8, zorder=0, label="persistencia")
        for yi, v in zip(y, total):
            if v > limite:
                ax.text(0.985 * limite, yi, f"sigue hasta {v:.4f}", va="center", ha="right", fontsize=9, color="w")
        columnas = (("base", "error_base", t["pct_base"]), ("modelo", "error_modelo", 100 - t["pct_base"]),
                    ("total", "error_total", None))
        for c, (nombre, columna, pct) in enumerate(columnas):
            x = (1.16 + 0.31 * c) * limite                 # los números van a la derecha de las barras
            ax.text(x, y[0] - 0.75, nombre, ha="right", va="bottom", fontweight="bold", fontsize=10)
            if pct is not None:
                ax.text(x + 0.15 * limite, y[0] - 0.75, f"% {nombre}", ha="right", va="bottom", fontsize=10,
                        color="#555555")
            for k, (yi, v) in enumerate(zip(y, t[columna])):
                negrita = pct is None and np.isclose(v, t[columna].min())
                ax.text(x, yi, f"{v:.4f}", ha="right", va="center", fontsize=10,
                        fontweight="bold" if negrita else "normal")
                if pct is not None:
                    ax.text(x + 0.15 * limite, yi, f"{pct.iloc[k]:.4f} %", ha="right", va="center", fontsize=10,
                            color="#555555")
        textos = [(etiquetas or {}).get(f"{m}|{base}", m).partition(", base ") for m in filas]
        ax.set_yticks(y, [texto[0] for texto in textos])
        ax.set(xlim=(0, 1.79 * limite), ylim=(y[-1] + 0.6, y[0] - 1.5))
        marcas = [m for m in ax.get_xticks() if m <= limite + 1e-9]
        ax.set_xticks(marcas)
        ax.spines["bottom"].set_bounds(0, limite)
        ax.set_title(f"base {textos[0][2] or base}", loc="left", fontweight="bold")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel(f"barras: error cuadrático a {h} día" + ("s" if h > 1 else "") + " / persistencia"
                        "      números: RMSE y % del error cuadrático", loc="left")
    axes[0].figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncol=3, fontsize=10)
    return axes


def pronostico_en_secuencia(ev: dict, modelo: str, unidades, tau, h: int = 1,
                            banda: str = "puntual", dias: int = 7, desde: int = 0, ax=None,
                            color: str = "C0", titulo: str | None = None):
    """Días de prueba seguidos: observado, pronóstico y banda.

    Si la evaluación trae la serie observada (`observado=`), la dibuja en gris detrás de la curva
    representada, que va en negro.

    Parámetros
    ----------
    ev : dict
        Evaluación de `pipelines.etapas.evaluar_modelos`.
    modelo : str
        Modelo a dibujar.
    unidades : array-like de fechas (T,)
        Fecha de cada fila de X.
    tau : array-like (G,)
        Grilla de τ para el eje.
    h : int, por defecto 1
        Horizonte del pronóstico.
    banda : {"puntual", "simultaneo"}, por defecto 'puntual'
        Tipo de banda.
    dias : int, por defecto 7
        Días seguidos a dibujar.
    desde : int, por defecto 0
        Primer día a dibujar, contado desde el inicio de la prueba.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    color : str, por defecto "C0"
        Color del pronóstico y su banda.
    titulo : str o None, por defecto None
        Título; None pone el horizonte.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Lo pedido (modelo, h, banda) debe estar en `ev`; si no, KeyError.
    - Los pronósticos deben traer banda (li y ls no None).
    """
    pred, li, ls = ev["pronosticos"][(modelo, h, banda)]
    obs, G = ev["obs"], len(tau)
    s = slice(desde, desde + dias)
    x = np.arange(obs[s].size)
    ax = ax or plt.subplots(figsize=(12, 3.6))[1]
    ax.fill_between(x, li[s].ravel(), ls[s].ravel(), color=color, alpha=0.2, lw=0, label=f"banda {banda}")
    if "obs_observado" in ev:
        ax.plot(x, ev["obs_observado"][s].ravel(), c="0.65", lw=0.8, label="observado")
    ax.plot(x, obs[s].ravel(), c="k", lw=1,
            label="curva representada" if "obs_observado" in ev else "observado")
    ax.plot(x, pred[s].ravel(), c=color, lw=1.6, label=modelo)
    fechas = pd.DatetimeIndex(unidades)[ev["i_ini"]:][s]
    for k in range(1, len(fechas)):
        ax.axvline(k * G - 0.5, c="gray", lw=0.4)
    ax.set_xticks(np.arange(len(fechas)) * G + G / 2, [f.strftime("%Y-%m-%d") for f in fechas], fontsize=8)
    ax.set_xlim(x[0], x[-1])
    ax.set_title(titulo or f"pronóstico a h={h}, días de prueba seguidos")
    ax.legend(fontsize=8, ncol=4)
    return ax


def serie_de_metricas(tabla: pd.DataFrame, metricas: dict, modelos=None, colores=None,
                      etiquetas: dict | None = None, nominal: dict | None = None, columnas: int = 2):
    """Métricas en ventanas móviles como series de tiempo: un panel por métrica y una línea por modelo.

    Cada punto es la métrica de una ventana completa, dibujada en su último día.

    Parámetros
    ----------
    tabla : pd.DataFrame
        La de `pipelines.etapas.metricas_en_ventanas`.
    metricas : dict[str, str]
        {título del panel: columna de `tabla`}.
    modelos : iterable de str o None, por defecto None
        Modelos a dibujar; None, todos los de la tabla.
    colores : iterable de str o None, por defecto None
        Color de cada modelo, en el mismo orden; None usa los de matplotlib.
    etiquetas : dict[str, str] o None, por defecto None
        {modelo: texto de la leyenda}; None usa los nombres.
    nominal : dict[str, float] o None, por defecto None
        {columna: valor prometido}, que se marca con una línea punteada, p. ej. {"picp": 0.95}.
    columnas : int, por defecto 2
        Paneles por fila.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Un eje por métrica.

    Restricciones
    -------------
    - KeyError si un modelo o una columna no está en la tabla.
    - Los ejes verticales no parten en 0: muestran cuándo cambia cada métrica. Si casi no cambia, el
      eje abarca ±10 % para no exagerarlo.
    """
    modelos = list(tabla.index.unique("modelo")) if modelos is None else list(modelos)
    filas = -(-len(metricas) // columnas)
    fig, axes = plt.subplots(filas, columnas, figsize=(15, 2.7 * filas + 0.26 * len(modelos)), sharex=True,
                             squeeze=False, layout="constrained")
    for ax, (titulo, columna) in zip(axes.flat, metricas.items()):
        for k, nombre in enumerate(modelos):
            s = tabla.loc[nombre, columna]
            ax.plot(s.index, s, lw=1.6, label=(etiquetas or {}).get(nombre, nombre),
                    color=None if colores is None else list(colores)[k])
        if nominal and columna in nominal:
            ax.axhline(nominal[columna], c="k", ls="--", lw=0.8)
        abajo, arriba = ax.get_ylim()
        if arriba - abajo < 0.1 * abs(arriba):             # casi constante: que el eje no lo exagere
            medio = (abajo + arriba) / 2
            ax.set_ylim(0.9 * medio, 1.1 * medio)
        fechas = AutoDateLocator(maxticks=7)
        ax.xaxis.set_major_locator(fechas)
        ax.xaxis.set_major_formatter(DateFormatter("%Y-%m"))
        ax.set_title(titulo, fontsize=11)
        ax.grid(axis="y", lw=0.4, alpha=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.flat[len(metricas):]:
        ax.set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower left", fontsize=9, frameon=False)
    return axes.ravel()[:len(metricas)]
