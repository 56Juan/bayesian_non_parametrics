"""Gráficos de los factores predictivos de Kargin y Onatski (`models.far.far_ko`).

Reciben los errores de la `Seleccion` de `seleccionar_factores` ({(k, α): RMSE_F}, o la
`Seleccion` misma) o un `FactoresPredictivos` ajustado.

Funciones
---------
- `mapa_validacion(errores, ...)`: dibuja el RMSE de validación sobre (k, α), en % sobre el mínimo
  y escala log.
- `factores(modelo, ...)`: dibuja los primeros factores predictivos: pesos b_j por rezago y cargas
  a_j.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

__all__ = ["mapa_validacion", "factores"]


def mapa_validacion(errores: dict, elegido=None, rango: int | None = None, piso: float = 1e-3,
                    ax=None, titulo: str | None = None):
    """RMSE de validación sobre (k, α), en % sobre el mínimo y escala log.

    Marca el (k, α) `elegido` y, con `rango`, el rango efectivo de Ψ: por encima de esa fila los k
    empatan.

    Parámetros
    ----------
    errores : dict o Seleccion
        {(k, α): RMSE_F}, o la `Seleccion` de `seleccionar_factores`.
    elegido : tuple[int, float] o None, por defecto None
        (k, α) que se marca con una estrella.
    rango : int o None, por defecto None
        Rango efectivo de Ψ; se dibuja sólo si es uno de los k evaluados.
    piso : float, por defecto 0.001
        Porcentaje mínimo de la escala: lo que queda bajo `piso` se pinta como `piso`.
    ax : matplotlib.axes.Axes o None, por defecto None
        Ejes donde dibujar; None crea una figura nueva.
    titulo : str o None, por defecto None
        Título; None usa el propio.

    Devuelve
    --------
    matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - `elegido` debe ser uno de los candidatos evaluados (ValueError); `piso` > 0.
    - Las combinaciones no ajustables quedan en blanco.
    """
    errores = getattr(errores, "errores", errores)          # acepta una `Seleccion`
    ks = sorted({k for k, _ in errores})
    alphas = sorted({a for _, a in errores})
    E = np.full((len(ks), len(alphas)), np.nan)
    for (k, a), e in errores.items():
        E[ks.index(k), alphas.index(a)] = e
    exceso = 100 * (E / np.nanmin(E) - 1)
    ax = ax or plt.subplots(figsize=(5, 5.5))[1]
    im = ax.imshow(np.clip(exceso, piso, None), origin="lower", aspect="auto", cmap="viridis",
                   norm=LogNorm(vmin=piso, vmax=max(np.nanmax(exceso), 10 * piso)))
    ax.figure.colorbar(im, ax=ax, shrink=0.85, label="% sobre el mínimo")
    filas = range(0, len(ks), max(1, len(ks) // 12))
    ax.set_yticks(filas, [ks[i] for i in filas])
    ax.set_xticks(range(len(alphas)), [f"{a:.0e}" for a in alphas], rotation=45)
    if rango is not None and rango in ks:
        ax.axhline(ks.index(rango) + 0.5, c="w", ls="--", lw=1, label=f"rango efectivo = {rango}")
    if elegido is not None:
        k, a = elegido
        ax.plot(alphas.index(a), ks.index(k), "*", c="C3", ms=15, mec="w",
                label=f"elegido: k = {k}, α = {a:.0e}")
    ax.set(xlabel="α (relativo a tr Γ / dim)", ylabel="k", title=titulo or "RMSE de validación")
    ax.legend(fontsize=8, loc="upper right")
    return ax


def factores(modelo, n: int = 3, axes=None, ponderar: bool = False):
    """Primeros factores predictivos: pesos b_j por rezago y cargas a_j.

    El factor es la suma sobre rezagos de ∫ b_j (X - μ), y a_j es la curva que suma un factor
    unitario al pronóstico; en la leyenda, la parte de Σσ² de cada factor. Con `ponderar`, b_j(s)
    w(s)/w̄: el peso de X(s) en el factor por paso medio de la grilla, como `etapas.nucleo` (sin
    ponderar, b_j sale doble en los bordes, donde el peso trapezoidal es la mitad).

    Parámetros
    ----------
    modelo : FactoresPredictivos
        Modelo ajustado.
    n : int, por defecto 3
        Número de factores; se recorta a `d_`.
    axes : arreglo de Axes o None, por defecto None
        Al menos nrez + 1 ejes: pesos en los primeros (misma escala), cargas en el último, el resto
        se apaga; None crea una figura nueva.
    ponderar : bool, por defecto False
        True multiplica b_j por el peso relativo de cuadratura.

    Devuelve
    --------
    arreglo de matplotlib.axes.Axes
        Los ejes dibujados.

    Restricciones
    -------------
    - El modelo debe estar ajustado.
    - Con menos de nrez + 1 ejes, cargas y pesos se superponen o hay IndexError.
    """
    L, G, tau = modelo.rezagos_, modelo.tau.size, modelo.tau
    n = min(n, modelo.d_)
    axes = axes if axes is not None else plt.subplots(1, len(L) + 1, figsize=(5 * (len(L) + 1), 3.6))[1]
    parte = modelo.importancia_ / modelo.importancia_.sum()
    P = modelo.pesos_[:n] * (np.tile(modelo.w / modelo.w.mean(), len(L)) if ponderar else 1.0)
    for a, i in enumerate(L):
        for j in range(n):
            axes[a].plot(tau, P[j, a * G:(a + 1) * G], c=f"C{j}", lw=1.3)
        axes[a].set_title(f"pesos b_j{'·w/w̄' if ponderar else ''}, rezago {i}")
    for j in range(n):
        axes[-1].plot(tau, modelo.cargas_[j], c=f"C{j}", lw=1.3,
                      label=f"factor {j + 1} ({parte[j]:.1%} de Σσ²)")
    axes[-1].set_title("cargas a_j")
    axes[-1].legend(fontsize=8)
    lim = 1.05 * np.abs(P).max()
    for ax in axes[:len(L)]:
        ax.set_ylim(-lim, lim)
    for ax in axes[len(L):-1]:
        ax.axis("off")
    for ax in (*axes[:len(L)], axes[-1]):
        ax.axhline(0, c="k", lw=0.5)
        ax.set_xlabel("τ")
    return axes
