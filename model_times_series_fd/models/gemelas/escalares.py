"""Gemelas escalares del FAR: modelos sin estructura funcional, con el contrato `ModeloFAR`.

Con el contrato comparten partición, alineación y bandas (cuantiles de residuos de
entrenamiento) con el FAR, así que la comparación es con los mismos datos:

* `Media`: curva media de entrenamiento.
* `Ingenuo`: persistencia (estacion=1) o semanal (estacion=7).
* `T1Nivel`: AR sobre el nivel y_t = ∫X_t; pronóstico = media + (ŷ - ȳ), iterado.
* `T2UltimoValor`: MCO por tau de X_{t+h}(tau) sobre el último valor del día z_t = X_t(tau_G)
  y sus rezagos; directo por h.
* `T3PorPunto`: un AR escalar independiente por tau, iterado.

No distinguen modo: `modos = ("iterado",)`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..far.comun import ModeloFAR, curvas, validar_por_prediccion
from ...utils.quadrature import como_dominio

__all__ = ["Media", "Ingenuo", "T1Nivel", "T2UltimoValor", "T3PorPunto", "CANDIDATOS",
           "seleccionar_gemelas"]

CANDIDATOS = {
    "T1": [tuple(range(1, p + 1)) for p in range(1, 8)] + [(1, 7)],
    "T2": [(1,), (1, 7)],
    "T3": [(1,), (1, 7), tuple(range(1, 8))],
}


class _Escalar(ModeloFAR):
    modos = ("iterado",)

    def nucleo(self, rezago=None):
        raise NotImplementedError("Las gemelas escalares no tienen núcleo funcional.")

    def radio_espectral(self) -> float:
        return float("nan")

    def proporcion_explicada(self) -> float:
        return float("nan")


def _mco(S, y):
    """MCO con intercepto, y ~ c + S @ phi; y puede tener varias columnas."""
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(S)), S]), y, rcond=None)
    return b[0], b[1:]


def _iterar(E, c, phi, rezagos, h):
    """AR iterado h pasos; E (n, m, ...) es el estado con el más reciente primero."""
    for _ in range(h):
        nuevo = c + sum(phi[a] * E[:, i - 1] for a, i in enumerate(rezagos))
        E = np.concatenate([nuevo[:, None], E[:, :-1]], axis=1)
    return E[:, 0]


class Media(_Escalar):
    def __init__(self, tau, pesos_tau=None):
        super().__init__(tau, pesos_tau, 1)

    def ajustar(self, X) -> "Media":
        self.X_ent_ = curvas(X, self.tau.size)
        self.mu_ = self.X_ent_.mean(axis=0)
        return self

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        return np.tile(self.mu_, (curvas(X, self.tau.size).shape[0], 1))


class Ingenuo(_Escalar):
    """X̂_{t+h} = X_{t+h-k}, k = estacion * ceil(h / estacion)."""

    def __init__(self, tau, estacion: int = 1, pesos_tau=None):
        super().__init__(tau, pesos_tau, int(estacion))
        self.estacion = int(estacion)

    def ajustar(self, X) -> "Ingenuo":
        self.X_ent_ = curvas(X, self.tau.size)
        return self

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        k = self.estacion * int(np.ceil(h / self.estacion))
        return self._estado(curvas(X, self.tau.size))[:, k - h]


class T1Nivel(_Escalar):
    def __init__(self, tau, rezagos=1, pesos_tau=None):
        super().__init__(tau, pesos_tau, rezagos)

    def ajustar(self, X) -> "T1Nivel":
        X = self.X_ent_ = curvas(X, self.tau.size)
        self.mu_ = X.mean(axis=0)
        y = X @ self.w
        self.ybar_ = y.mean()
        o = np.arange(self.m - 1, len(y) - 1)
        if o.size <= len(self.rezagos_) + 1:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        S = np.column_stack([y[o + 1 - i] for i in self.rezagos_])
        self.c_, self.phi_ = _mco(S, y[o + 1])
        return self

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        y = curvas(X, self.tau.size) @ self.w
        yh = _iterar(self._estado(y[:, None])[:, :, 0], self.c_, self.phi_, self.rezagos_, h)
        return self.mu_ + (yh - self.ybar_)[:, None]


class T2UltimoValor(_Escalar):
    def __init__(self, tau, rezagos=1, pesos_tau=None):
        super().__init__(tau, pesos_tau, rezagos)

    def ajustar(self, X) -> "T2UltimoValor":
        self.X_ent_ = curvas(X, self.tau.size)
        self._coef = {}
        self._coef_h(1)
        return self

    def _coef_h(self, h: int) -> np.ndarray:
        if h not in self._coef:
            X = self.X_ent_
            z = X[:, -1]
            o = np.arange(self.m - 1, len(z) - h)
            if o.size <= len(self.rezagos_) + 1:
                raise ValueError("Muy pocas curvas para estos rezagos y este h.")
            D = np.column_stack([np.ones(o.size)] + [z[o + 1 - i] for i in self.rezagos_])
            self._coef[h], *_ = np.linalg.lstsq(D, X[o + h], rcond=None)
        return self._coef[h]

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        B = self._coef_h(h)
        E = self._estado(curvas(X, self.tau.size)[:, -1:])[:, :, 0]
        D = np.column_stack([np.ones(len(E))] + [E[:, i - 1] for i in self.rezagos_])
        return D @ B


class T3PorPunto(_Escalar):
    def __init__(self, tau, rezagos=(1, 7), pesos_tau=None):
        super().__init__(tau, pesos_tau, rezagos)

    def ajustar(self, X) -> "T3PorPunto":
        X = self.X_ent_ = curvas(X, self.tau.size)
        o = np.arange(self.m - 1, len(X) - 1)
        if o.size <= len(self.rezagos_) + 1:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        G = X.shape[1]
        self.c_, self.phi_ = np.empty(G), np.empty((len(self.rezagos_), G))
        for g in range(G):
            S = np.column_stack([X[o + 1 - i, g] for i in self.rezagos_])
            self.c_[g], self.phi_[:, g] = _mco(S, X[o + 1, g])
        return self

    def predecir(self, X, h: int = 1, modo: str = "iterado") -> np.ndarray:
        return _iterar(self._estado(curvas(X, self.tau.size)), self.c_, self.phi_,
                       self.rezagos_, h)


_CLASES = {"T1": T1Nivel, "T2": T2UltimoValor, "T3": T3PorPunto}


def seleccionar_gemelas(X_ent, tau, candidatos=None, h_val: int = 1, frac_val: float = 0.2,
                        pliegues: int = 1, pesos_tau=None) -> tuple[dict, pd.DataFrame]:
    """Ajusta con `X_ent` las referencias y las gemelas T1-T3, con sus rezagos elegidos por
    validación hacia adelante dentro de `X_ent` (`validar_por_prediccion`).

    Devuelve ({nombre: modelo ajustado}, tabla de validación). Nombres: media, persistencia,
    semanal, T1, T2, T3. `candidatos` reemplaza entradas de `CANDIDATOS`.
    """
    dom = como_dominio(tau, pesos_tau)
    X_ent = np.asarray(X_ent, dtype=float)
    cand = {**CANDIDATOS, **(candidatos or {})}
    modelos = {"media": Media(dom).ajustar(X_ent),
               "persistencia": Ingenuo(dom, 1).ajustar(X_ent),
               "semanal": Ingenuo(dom, 7).ajustar(X_ent)}
    filas = []
    for nombre, Clase in _CLASES.items():
        elegido, errores = validar_por_prediccion(
            X_ent, dom, lambda r, C=Clase: C(dom, list(r)), [tuple(r) for r in cand[nombre]],
            h_val, "iterado", frac_val, pliegues)
        modelos[nombre] = Clase(dom, list(elegido)).ajustar(X_ent)
        filas += [{"gemela": nombre, "rezagos": str(list(r)), "rmse_val": e, "elegido": r == elegido}
                  for r, e in errores.items()]
    return modelos, pd.DataFrame(filas)
