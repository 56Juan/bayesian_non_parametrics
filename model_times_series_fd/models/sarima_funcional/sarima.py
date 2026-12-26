"""SARIMA funcional: SARIMA multiplicativo con operadores, sobre los scores de una FPCA.

    Phi(B) Phi_s(B^s) W_t = Theta(B) Theta_s(B^s) eps_t,
    W_t = (1 - B)^d (1 - B^s)^D (U_t - mu),        X_t = U_t + efecto de las exógenas,

con Phi(B) = I - Phi_1 B - ... - Phi_p B^p, y lo mismo Phi_s, Theta y Theta_s; cada coeficiente
es un operador integral. La ecuación es la del SARMAHX de Mestre, Portela, Muñoz San Roque y
Alonso (2020, IJEPES 121, 106083), con dos diferencias: los operadores se estiman en las d
primeras autofunciones de U_t (ellos usan sumas de sigmoides) y las exógenas entran como regresión
con errores SARIMA (ellos las suman dentro de la recursión). Casos particulares:

* (0, 0, 0)(1, 0, 0)_s: el SFAR(1) de Zamani, Haghbin, Hashemi y Hyndman (2022, JTSA 43(2),
  197-218).
* (p, 0, 0)(0, 0, 0): el FAR(p) por MCO sobre los scores (`far_bosq`).
* operadores="diagonal": un SARIMA univariado por score, como Hyndman y Ullah (2007, CSDA 51(10),
  4942-4956).

La FPCA es la de las curvas sin diferenciar, como en `far_bosq`, y las diferencias se aplican a
los scores: lo que queda fuera de las componentes se pronostica con la media.

Funciones
---------
- `seleccionar_sarima(X, tau, ...)`: elige órdenes y componentes por validación.

Clases
------
- `SARIMAFuncional`: SARIMA funcional con el contrato `ModeloFAR`.
    - `ajustar(X, ...)`: FPCA, diferencia y máxima verosimilitud condicional.
    - `predecir(X, ...)`: pronostica, iterado a h pasos, desde cada origen.
    - `radio_espectral()`, `radio_ma()`: estabilidad del AR e invertibilidad del MA.
    - `nucleo(...)`: núcleo del operador AR de un rezago.
"""

from __future__ import annotations

import itertools
from functools import partial

import numpy as np

from ...utils.quadrature import como_dominio
from ..far.comun import (ModeloFAR, Seleccion, bloques_de_validacion, criterio_componentes, curvas,
                         horizontes_validacion, seleccionar_por_validacion)
from .estimacion import estimar, innovaciones
from .polinomios import coef_diferencia, diferenciar, radio

__all__ = ["SARIMAFuncional", "seleccionar_sarima"]

OPERADORES = ("completo", "diagonal")


def _ordenes(orden, estacional) -> tuple[tuple, tuple]:
    """Valida (p, d, q) y (P, D, Q, s).

    Parámetros
    ----------
    orden, estacional : iterable de int
        Órdenes regular y estacional.

    Devuelve
    --------
    tuple[tuple, tuple]
        Los mismos, como tuplas de int.

    Restricciones
    -------------
    - Enteros >= 0; s >= 2 si hay parte estacional (ValueError).
    """
    o, e = tuple(int(v) for v in orden), tuple(int(v) for v in estacional)
    if len(o) != 3 or len(e) != 4 or min(o + e) < 0:
        raise ValueError("orden es (p, d, q) y estacional (P, D, Q, s), con enteros >= 0.")
    if any(e[:3]) and e[3] < 2:
        raise ValueError("Con parte estacional, el período s debe ser >= 2.")
    return o, e[:3] + (max(e[3], 1),)


class SARIMAFuncional(ModeloFAR):
    """SARIMA funcional (p, d, q)(P, D, Q)_s, con exógenas opcionales.

    Implementa el contrato `ModeloFAR`: mismas particiones, bandas y evaluación que los FAR.

    Modelo
    ------
    Phi(B) Phi_s(B^s) W_t = Theta(B) Theta_s(B^s) eps_t, W_t la curva centrada y diferenciada
    (ver el módulo).

    Supuestos
    ---------
    - W_t es estacionaria y el MA es invertible.
    - Los errores eps_t son curvas de media cero, no correlacionadas en el tiempo.
    - Con diferencias no hay deriva: W_t tiene media cero.
    - Curvas sin faltantes, en la misma grilla y a intervalos regulares.

    Parámetros del modelo
    ---------------------
    - Operadores Phi_i, Phi_s,j, Theta_i, Theta_s,j; matrices (k, k) sobre los scores.
    - k (`d_`), las componentes de la FPCA.

    Ajuste
    ------
    FPCA de las curvas, diferencia de los scores y máxima verosimilitud gaussiana condicional
    (`estimacion`).

    Parámetros
    ----------
    dominio : Dominio o array-like (G,)
        Grilla y pesos de cuadratura.
    orden : tuple[int, int, int], por defecto (1, 0, 0)
        (p, d, q): AR, diferencias y MA regulares.
    estacional : tuple[int, int, int, int], por defecto (0, 0, 0, 7)
        (P, D, Q, s): AR, diferencias, MA estacionales y período en días.
    componentes : int, float o "prediccion", por defecto 'prediccion'
        int, k fijo; float en (0, 1], proporción de varianza; "prediccion", el k de menor
        RMSE_F en validación hacia adelante.
    operadores : {"completo", "diagonal"}, por defecto 'completo'
        "completo": cada score depende de todos; "diagonal": un SARIMA por score.
    max_componentes : int, por defecto 6
        Tope de k en "varianza" y "prediccion".
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    h_val : int o tuple[int, ...], por defecto 1
        Horizonte de la validación; con varios se promedian los RMSE_F.
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.

    Atributos
    ---------
    Phi_, Phi_s_, Theta_, Theta_s_ : list[np.ndarray (k, k)]
        Operadores de cada factor, sobre los scores.
    A_, M_ : dict[int, np.ndarray (k, k)]
        AR y MA expandidos, por rezago.
    mu_ : np.ndarray (G,)
        Curva media de entrenamiento.
    autofunciones_, autovalores_, scores_ : np.ndarray
        FPCA de las curvas, sin el efecto de las exógenas.
    m : int
        Días de historia que pide `predecir`: los del AR y las diferencias y, si hay MA, los
        necesarios para estimar el arranque de las innovaciones. Se conoce tras ajustar.
    convergio_ : bool
        Si el optimizador terminó por tolerancia.

    Restricciones
    -------------
    - Órdenes enteros >= 0, `operadores` admitido y las de `componentes` (ValueError).
    - Con operadores completos los parámetros crecen como k² por término.
    """

    metodo = "sarima"

    def __init__(self, dominio, orden=(1, 0, 0), estacional=(0, 0, 0, 7),
                 componentes="prediccion", operadores: str = "completo", *,
                 max_componentes: int = 6, frac_val: float = 0.2, pliegues: int = 1, h_val=1,
                 pliegue=None):
        """Valida la configuración.

        Parámetros
        ----------
        Los de la clase (ver `SARIMAFuncional`).

        Restricciones
        -------------
        - ValueError si los órdenes, `componentes`, `operadores` o la validación no son válidos.
        """
        self.orden, self.estacional = _ordenes(orden, estacional)
        (p, _, q), (P, _, Q, s) = self.orden, self.estacional
        rez = {i + j * s for a, b in ((p, P), (q, Q)) for i in range(a + 1) for j in range(b + 1)}
        super().__init__(dominio, None, sorted(rez - {0}) or 1)
        self._criterio = criterio_componentes(componentes)
        if operadores not in OPERADORES:
            raise ValueError(f"operadores debe ser uno de {OPERADORES}; recibido {operadores!r}.")
        if max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        hs = horizontes_validacion(h_val)
        bloques_de_validacion(100, frac_val, pliegues)            # valida frac_val y pliegues
        self.componentes, self.operadores = componentes, operadores
        self.max_componentes = int(max_componentes)
        self._validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues),
                                h_val=hs[0] if len(hs) == 1 else hs)
        self._pliegue = pliegue
        self._delta = coef_diferencia(self.orden[1], self.estacional[1], s)
        self.mu_ = self.d_ = self.A_ = self.M_ = None

    # ---------- ajuste ----------
    def ajustar(self, X, exogenas=None, seleccion=None) -> "SARIMAFuncional":
        """Estima las exógenas, la FPCA y los operadores.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
        exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
            Variables exógenas de los mismos días que X (ver `far.comun.exogenas`). Con
            diferencias, sus coeficientes se estiman sobre las series diferenciadas.
        seleccion : Seleccion o None, por defecto None
            La de `seleccionar_sarima`, si el modelo salió de ahí.

        Devuelve
        --------
        SARIMAFuncional
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - ValueError si las curvas no alcanzan para los órdenes o k supera su rango.
        """
        X = curvas(X, self.tau.size)
        (p, _, q), (P, _, Q, s) = self.orden, self.estacional
        T, nd = X.shape[0], self._delta.size - 1
        if T <= nd + p + P * s + 3:
            raise ValueError(f"Muy pocas curvas (T={T}) para estos órdenes.")
        self.X_ent_, self._seleccion = X, None
        self.mu_ = X.mean(axis=0)
        U = self._regresion(X, exogenas, (lambda Y: diferenciar(Y, self._delta)) if nd else None)
        raiz_w = np.sqrt(self.w)
        Z = (U - self.mu_) * raiz_w                        # L2 -> euclidiana
        _, sv, Vt = np.linalg.svd(Z, full_matrices=False)
        self.autovalores_ = self.importancia_ = sv**2 / Z.shape[0]
        k = self._elegir_k(X, sv, max(1, int(np.sum(sv > 1e-10 * sv[0]))))
        Vt = Vt[:k] * np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(axis=1)])[:, None]
        self.d_, self.autofunciones_, self.scores_ = k, Vt / raiz_w, Z @ Vt.T
        r = estimar(diferenciar(self.scores_, self._delta), (p, q), (P, Q, s), self.operadores == "diagonal")
        self.Phi_, self.Phi_s_, self.Theta_, self.Theta_s_ = (
            r[c] for c in ("Phi", "Phi_s", "Theta", "Theta_s"))
        self.A_, self.M_, self.sigma_ = r["A"], r["M"], r["sigma"]
        self.convergio_, self.n_parametros_ = r["convergio"], r["n_parametros"]
        base = nd + max(self.A_, default=0)
        self.m = max(1, base + self._arranque(T))
        self.n_obs_ = (T, T - base)
        if seleccion is not None:
            self._seleccion, self._criterio = seleccion, seleccion.criterio
        return self

    def _arranque(self, T: int) -> int:
        """Días para que el efecto del arranque de las innovaciones baje a 1e-3.

        Parámetros
        ----------
        T : int
            Curvas de entrenamiento.

        Devuelve
        --------
        int
            log(1e-3) / log(radio del MA), entre el rezago máximo del MA y T // 4; 0 sin MA.

        Restricciones
        -------------
        - Con un MA casi no invertible queda en el tope T // 4.
        """
        if not self.M_:
            return 0
        rho, tope = self.radio_ma(), max(T // 4, 1)
        dias = tope if rho >= 1 else int(np.ceil(np.log(1e-3) / np.log(max(rho, 1e-6))))
        return min(max(dias, max(self.M_)), tope)

    def _elegir_k(self, X, sv, rango: int) -> int:
        """Número de componentes según el criterio.

        Parámetros
        ----------
        X : np.ndarray (T, G)
            Curvas de entrenamiento.
        sv : np.ndarray
            Valores singulares de las curvas centradas.
        rango : int
            Su rango numérico.

        Devuelve
        --------
        int
            k elegido; con "prediccion" deja también la `Seleccion`.

        Restricciones
        -------------
        - ValueError si el k fijo supera el rango o ningún candidato es ajustable.
        """
        tope = min(self.max_componentes, rango)
        if self._criterio == "fijo":
            if self.componentes > rango:
                raise ValueError(f"componentes={self.componentes} supera el rango {rango}.")
            return int(self.componentes)
        if self._criterio == "varianza":
            acum = np.cumsum(sv**2) / np.sum(sv**2)
            return min(int(np.searchsorted(acum, self.componentes - 1e-12)) + 1, tope)
        v = self._validacion
        k, self._seleccion = seleccionar_por_validacion(
            X, self.dominio, self._con_k, range(1, tope + 1), "prediccion", ("d",), v["frac_val"],
            v["pliegues"], v["h_val"], self._pliegue, self.exo_ent_)
        return int(k)

    def _con_k(self, k) -> "SARIMAFuncional":
        """Copia sin ajustar con k componentes fijas.

        Parámetros
        ----------
        k : int
            Componentes.

        Devuelve
        --------
        SARIMAFuncional
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` con el original.
        """
        return SARIMAFuncional(self.dominio, self.orden, self.estacional, int(k), self.operadores)

    def _clon(self) -> "SARIMAFuncional":
        """Copia sin ajustar con la misma configuración (la regla, no el k resuelto).

        Devuelve
        --------
        SARIMAFuncional
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` y el `pliegue` con el original.
        """
        return SARIMAFuncional(self.dominio, self.orden, self.estacional, self.componentes,
                               self.operadores, max_componentes=self.max_componentes,
                               pliegue=self._pliegue, **self._validacion)

    def _replica(self) -> "SARIMAFuncional":
        """Copia sin ajustar con el k ya resuelto, para `residuos_validacion`.

        Devuelve
        --------
        SARIMAFuncional
            Modelo nuevo con `componentes = d_`.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return self._con_k(self.d_)

    # ---------- pronostico ----------
    def predecir(self, X, h: int = 1, exogenas=None) -> np.ndarray:
        """Pronóstico iterado a h pasos desde cada origen con historia completa.

        Las innovaciones se recalculan sobre el bloque, con el arranque estimado en sus primeros m
        días; las futuras valen cero.

        Parámetros
        ----------
        X : array-like (n, G)
            Bloque contiguo de curvas en orden temporal, con n >= m.
        h : int, por defecto 1
            Horizonte del pronóstico, en pasos (días).
        exogenas : pd.DataFrame o array-like (n + h, q) o None, por defecto None
            Exógenas de los días de X y de los h siguientes; obligatorias si se ajustó con ellas.

        Devuelve
        --------
        np.ndarray (n - m + 1, G)
            La fila j pronostica la curva h pasos después de X[j + m - 1], sólo con X[:j + m].

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError), h >= 1 y n >= m (ValueError).
        """
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        X = curvas(X, self.tau.size)
        n, m, k, nd = X.shape[0], self.m, self.d_, self._delta.size - 1
        if n < m:
            raise ValueError(f"Se necesitan al menos {m} curvas de historia; recibidas {n}.")
        U, efecto = self._separar_exogenas(X, h, exogenas)
        xi = ((U - self.mu_) * self.w) @ self.autofunciones_.T
        w = diferenciar(xi, self._delta)
        e = innovaciones(w, self.A_, self.M_, self.sigma_, m - nd)
        o = np.arange(m - 1, n)                                   # orígenes
        # historia de cada origen, con lo más reciente primero y ceros antes del bloque
        def historia(v, L):
            v = np.vstack([np.zeros((L, v.shape[1])), v])
            return np.stack([v[v.shape[0] - n + o - j] for j in range(L)], axis=1)
        W, E = historia(w, max(self.A_, default=1)), historia(e, max(self.M_, default=1))
        H = np.stack([xi[o - j] for j in range(nd)], axis=1) if nd else None
        for _ in range(h):
            nuevo = (sum((W[:, l - 1] @ A.T for l, A in self.A_.items()), np.zeros((o.size, k)))
                     - sum((E[:, l - 1] @ M.T for l, M in self.M_.items()), 0))
            W = np.concatenate([nuevo[:, None], W[:, :-1]], axis=1)
            E = np.concatenate([np.zeros((o.size, 1, k)), E[:, :-1]], axis=1)
            if nd:                                                # integra la diferencia
                nuevo = nuevo - np.tensordot(H, self._delta[1:], axes=(1, 0))
                H = np.concatenate([nuevo[:, None], H[:, :-1]], axis=1)
        return self.mu_ + nuevo @ self.autofunciones_ + efecto

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        """Radio espectral del AR de la serie diferenciada.

        Devuelve
        --------
        float
            < 1 si es estacionaria; no cuenta las raíces unitarias de las diferencias.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return radio(self.A_)

    def radio_ma(self) -> float:
        """Radio espectral del MA.

        Devuelve
        --------
        float
            < 1 si es invertible; cerca de 1 suele indicar una diferencia de más.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return radio(self.M_)

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """Núcleo del operador AR expandido de un rezago, sobre la serie diferenciada.

        Parámetros
        ----------
        rezago : int o None, por defecto None
            Rezago del núcleo; None usa el menor.

        Devuelve
        --------
        np.ndarray (G, G)
            Fila τ (curva pronosticada), columna s (curva de origen).

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError) y el rezago, estar en el AR (ValueError).
        """
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = min(self.A_, default=0) if rezago is None else int(rezago)
        if i not in self.A_:
            raise ValueError(f"rezago {i} no esta en el AR: {sorted(self.A_)}.")
        return self.autofunciones_.T @ self.A_[i] @ self.autofunciones_

    def _estimador(self) -> str:
        """Nombre del estimador, para `resumen`.

        Devuelve
        --------
        str
            "mv_condicional".

        Restricciones
        -------------
        - Sólo descriptivo.
        """
        return "mv_condicional"

    def _resumen_propio(self) -> dict:
        """Entradas de `resumen` propias del SARIMA.

        Devuelve
        --------
        dict
            orden, estacional, operadores, radio_ma, n_parametros y convergio.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return {"orden": self.orden, "estacional": self.estacional, "operadores": self.operadores,
                "radio_ma": self.radio_ma(), "n_parametros": self.n_parametros_,
                "convergio": self.convergio_}

    def __repr__(self) -> str:
        """Descripción del modelo en una línea.

        Devuelve
        --------
        str
            Órdenes y, si está ajustado, k y su criterio.

        Restricciones
        -------------
        - No dispara la validación de `seleccion_`.
        """
        (P, D, Q, s), cola = self.estacional, ", sin ajustar"
        if self.A_ is not None:
            cola = f", d={self.d_} por {self._criterio}, ρ={self.radio_espectral():.2f}"
        return f"SARIMAFuncional({self.orden}({P}, {D}, {Q})_{s}, {self.operadores}{cola})"


class _QueConverge(SARIMAFuncional):
    """SARIMA que rechaza los ajustes que no convergen; sólo para `seleccionar_sarima`."""

    def ajustar(self, X, exogenas=None, seleccion=None) -> "SARIMAFuncional":
        """El de `SARIMAFuncional`, con ValueError si el optimizador no termina.

        Parámetros
        ----------
        Los de `SARIMAFuncional.ajustar`.

        Restricciones
        -------------
        - ValueError si no converge: un óptimo a medias cambia al volver a ejecutar.
        """
        super().ajustar(X, exogenas, seleccion)
        if not self.convergio_:
            raise ValueError("El ajuste no convergió.")
        return self


def _candidato(dominio, operadores: str, c) -> SARIMAFuncional:
    """Modelo sin ajustar de un candidato de `seleccionar_sarima`.

    Parámetros
    ----------
    dominio : Dominio
        Grilla y pesos de cuadratura.
    operadores : str
        Forma de los operadores.
    c : tuple
        (componentes, orden, estacional).

    Devuelve
    --------
    SARIMAFuncional
        Listo para `ajustar`.

    Restricciones
    -------------
    - Función del módulo, para poder enviarla a otro proceso.
    """
    return _QueConverge(dominio, c[1], c[2], c[0], operadores)


def seleccionar_sarima(X, tau, ordenes=((1, 0, 0), (1, 0, 1), (2, 0, 1), (1, 1, 1)),
                       estacionales=((1, 0, 0, 7), (1, 0, 1, 7), (0, 1, 1, 7), (1, 1, 1, 7)),
                       componentes=range(1, 9), k_ordenes: int | None = None,
                       operadores: str = "completo", frac_val: float = 0.2, *, pliegues: int = 1,
                       h_val=1, pliegue=None, exogenas=None,
                       procesos: int | None = None) -> tuple[dict, Seleccion]:
    """Elige órdenes y componentes por RMSE_F en validación hacia adelante.

    Con `k_ordenes` lo hace en dos pasos: primero los órdenes, todos con `k_ordenes` componentes, y
    después las componentes con los órdenes elegidos. Probar todas las combinaciones es más
    completo, pero mucho más lento.

    Con lo que devuelve, `SARIMAFuncional(dominio, **elegido).ajustar(X, seleccion=seleccion)`
    arma el modelo.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    ordenes : iterable de (p, d, q)
        Órdenes regulares a probar.
    estacionales : iterable de (P, D, Q, s)
        Órdenes estacionales a probar.
    componentes : iterable de int, por defecto 1 a 8
        Valores de k a probar.
    k_ordenes : int o None, por defecto None
        Componentes con que se comparan los órdenes; None prueba todas las combinaciones.
    operadores : {"completo", "diagonal"}, por defecto 'completo'
        Forma de los operadores.
    frac_val : float, por defecto 0.2
        Fracción final del entrenamiento que se usa para validar, en (0, 1).
    pliegues : int, por defecto 1
        Bloques consecutivos de la validación, con ventana expansiva.
    h_val : int o tuple[int, ...], por defecto 1
        Horizonte de la validación; con varios se promedian los RMSE_F.
    pliegue : callable o None, por defecto None
        `pliegue(a)` devuelve la corrección (n, G) que se suma a X en el bloque que empieza en a.
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Exógenas de los mismos días que X; pasarlas también al ajustar el elegido.
    procesos : int o None, por defecto None
        Candidatos que se prueban a la vez; None, de a uno.

    Devuelve
    --------
    tuple[dict, Seleccion]
        (argumentos del elegido, `Seleccion` con errores {(componentes, orden, estacional): RMSE_F}).

    Restricciones
    -------------
    - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
    - Los candidatos cuyo ajuste no converge se descartan; ValueError si no queda ninguno.
    """
    dom = como_dominio(tau)
    elegir = lambda cands: seleccionar_por_validacion(
        X, dom, partial(_candidato, dom, operadores), cands, "prediccion",
        ("componentes", "orden", "estacional"), frac_val, pliegues, h_val, pliegue, exogenas, procesos)
    pares = [_ordenes(o, e) for o, e in itertools.product(ordenes, estacionales)]
    ks = [int(k) for k in componentes]
    if k_ordenes is None:
        (k, o, e), sel = elegir([(k, *par) for par in pares for k in ks])
    else:
        (_, o, e), previa = elegir([(int(k_ordenes), *par) for par in pares])
        (k, o, e), sel = elegir([(k, o, e) for k in ks])
        errores = {**previa.errores, **sel.errores}
        sel = Seleccion.de_validacion("prediccion", (k, o, e), errores, list(errores), sel.validacion,
                                      sel.parametros)
    return {"orden": o, "estacional": e, "componentes": k, "operadores": operadores}, sel
