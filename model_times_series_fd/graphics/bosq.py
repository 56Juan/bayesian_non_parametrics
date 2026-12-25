"""Gráficos del diagnóstico del FAR de Bosq (FPCA truncada) en el notebook por metodología.

Las variantes se distinguen por color y marca (la misma en ambos gráficos); las `_dsem`,
ajustadas sobre X menos la media semanal de entrenamiento, van en guiones o sin relleno.

Funciones
---------
- `curva_validacion(errores, ...)`: dibuja el RMSE_F de validación contra el número de componentes,
  una línea por variante.
- `espectro_fpca(autovalores, ...)`: dibuja la varianza acumulada y los autovalores relativos de la
  FPCA de entrenamiento.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

__all__ = ["curva_validacion", "espectro_fpca"]

_MARCAS = ("*", "D", "s", "^", "v", "P")
_PALETA: dict[str, tuple[str, str]] = {}


def _estilo(etiqueta: str) -> tuple[str, str, bool]:
    """Color, marca y tipo de una variante, fijos dentro de la sesión.

    Parámetros
    ----------
    etiqueta : str
        Nombre de la variante; el sufijo "_dsem" indica la desestacionalizada.

    Devuelve
    --------
    tuple[str, str, bool]
        (color, marca, es_dsem); la variante y su `_dsem` comparten color y marca.

    Restricciones
    -------------
    - Los estilos se asignan por orden de aparición y se guardan en `_PALETA`; los colores se
      repiten después de 10 variantes.
    """
    base = etiqueta.removesuffix("_dsem")
    if base not in _PALETA:
        n = len(_PALETA)
        _PALETA[base] = (f"C{n % 10}", _MARCAS[n % len(_MARCAS)])
    return (*_PALETA[base], etiqueta.endswith("_dsem"))


def curva_validacion(errores: dict, elegidos: dict | None = None, K: int | None = None,
                     tope_relativo: float | None = 1.5, ax=None):
    """RMSE_F de validación contra el número de componentes, una línea por variante.

    Las variantes de un solo punto (regla de varianza) van sólo como marca. Sin `elegidos` se marca
    el primero con error <= mínimo * (1 + 1e-9), la regla de `validar_por_prediccion`.

    Parámetros
    ----------
    errores : dict[str, dict[int, float]]
        {etiqueta: {componentes: rmse}}.
    elegidos : dict[str, int] o None, por defecto None
        {etiqueta: componentes del modelo ajustado}, que se marcan.
    K : int o None, por defecto None
        Rango de la base, que se marca con una línea.
    tope_relativo : float o None, por defecto 1.5
        Corta el eje y en ese múltiplo del mínimo, sin ocultar las marcas de un solo punto; None no
        lo corta.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Cada elegido debe estar entre los componentes evaluados de su variante (KeyError).
    - Los errores deben ser de validación, no de la prueba.
    """
    ax = ax or plt.subplots(figsize=(6, 3.8))[1]
    minimo, puntos = np.inf, []
    for et, err in errores.items():
        x, y = np.array(list(err), dtype=float), np.array(list(err.values()), dtype=float)
        c, mk, dsem = _estilo(et)
        minimo = min(minimo, np.nanmin(y))
        if x.size == 1:
            puntos.append(y[0])
            ax.plot(x, y, mk, c=c, ms=8, mfc="none" if dsem else c, mew=1.5, label=f"{et} (p={int(x[0])})")
            continue
        k = (elegidos or {}).get(et)
        if k is None:
            k = int(x[np.flatnonzero(y <= np.nanmin(y) * (1 + 1e-9))[0]])
        ax.plot(x, y, "--" if dsem else "-", c=c, lw=1.2, marker="o", ms=2.5, label=f"{et} (elegido: {k})")
        ax.plot(k, err[k], mk, c=c, ms=11, mfc="none" if dsem else c, mew=1.5)
    if K is not None:
        ax.axvline(K, c="gray", ls=":", lw=1.2, label=f"K de la base = {K}")
    if tope_relativo:
        ax.set_ylim(0.97 * minimo, max([tope_relativo * minimo, *(1.04 * np.array(puntos))]))
    ax.set(xlabel="componentes (p en FAR(1), d en FAR con rezagos)", ylabel="RMSE_F de validación")
    ax.legend(fontsize=7)
    return ax


def espectro_fpca(autovalores: dict, elegidos: dict | None = None, varianza: float | None = None,
                  K: int | None = None, piso: float = 1e-12, axes=None):
    """Espectro de la FPCA de entrenamiento: varianza acumulada y autovalores relativos.

    Arriba, la varianza explicada acumulada; abajo, λ_j / λ_1 en escala log, cortada en `piso`. Los
    elegidos se marcan sobre la acumulada de su sufijo con el estilo de `curva_validacion`.

    Parámetros
    ----------
    autovalores : dict[str, array-like]
        {sufijo: λ_j de mayor a menor}, con sufijo "" (X) o "_dsem" (X menos la media semanal, en
        guiones).
    elegidos : dict[str, int] o None, por defecto None
        {etiqueta: componentes del modelo ajustado}, que se marcan.
    varianza : float o None, por defecto None
        Proporción de varianza que se marca con una línea.
    K : int o None, por defecto None
        Rango de la base, que se marca con una línea.
    piso : float, por defecto 1e-12
        Límite inferior del eje de λ_j / λ_1, > 0.
    axes : arreglo de 2 Axes o None, por defecto None
        Ejes (arriba, abajo); None crea una figura nueva.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - Cada etiqueta de `elegidos` necesita los autovalores de su sufijo (KeyError).
    - λ_1 > 0; los autovalores deben ser los de entrenamiento.
    """
    axes = axes if axes is not None else plt.subplots(2, 1, figsize=(6, 6), sharex=True)[1]
    acum = {}
    for suf, lam in autovalores.items():
        lam = np.asarray(lam, dtype=float)
        j = np.arange(1, lam.size + 1)
        acum[suf] = np.cumsum(lam) / lam.sum()
        ls, nom = ("--", "X − media semanal") if suf == "_dsem" else ("-", "X")
        axes[0].plot(j, acum[suf], ls, c="0.45", lw=1.2, label=nom)
        axes[1].plot(j, lam / lam[0], ls, c="0.45", lw=1.2, marker="o", ms=3, label=nom)
    vistos = set()
    for et, p in (elegidos or {}).items():
        c, mk, dsem = _estilo(et)
        base = et.removesuffix("_dsem")
        axes[0].plot(p, acum["_dsem" if dsem else ""][p - 1], mk, c=c, ms=10,
                     mfc="none" if dsem else c, mew=1.5, label=None if base in vistos else base)
        vistos.add(base)
    if varianza is not None:
        axes[0].axhline(varianza, c="k", ls=":", lw=0.8, label=f"{varianza:.0%} de la varianza")
    if K is not None:
        for a in axes:
            a.axvline(K, c="gray", ls=":", lw=1.2)
        axes[1].text(K + 0.4, piso * 100, f"j > K = {K}: λ_j ≈ 0\n(rango de la base)", fontsize=8)
    axes[0].set(ylabel="varianza explicada acumulada")
    axes[1].set(yscale="log", ylim=(piso, 3), xlabel="j (componente)", ylabel="λ_j / λ_1")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].legend(fontsize=7, loc="upper right")
    return axes
