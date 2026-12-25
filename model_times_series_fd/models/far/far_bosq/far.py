"""FAR de Bosq: FPCA truncada a d componentes y autorregresión sobre los scores.

    X_t - mu = sum_{i in rezagos} Psi_i (X_{t-i} - mu) + eps_t

Scores xi_j = <X - mu, v_j>, con v_j las autofunciones de la covarianza C_0 de entrenamiento.
El estimador del operador lo fijan los rezagos (no es un parámetro):

* `rezagos == [1]`: Yule-Walker, el estimador de Bosq (2000, cap. 8) Psi = pi^d D_n C_n~^{-1};
  en scores A = C_1 Lambda^{-1}.
* más rezagos: MCO de xi_t sobre los scores apilados [xi_{t-i}].

A h pasos el pronóstico es iterado: A se aplica h veces, cada vez sobre el pronóstico anterior.

`componentes` fija el truncamiento:
  int            d fijo.
  float (0, 1]   menor d cuya proporción de varianza explicada alcanza ese valor.
  "prediccion"   d que minimiza el RMSE_F en validación hacia adelante (`frac_val`, `pliegues`,
                 `h_val`), candidatos 1..max_componentes (G por defecto); empate: gana el menor.
Todo (mu, autofunciones, Psi, d) sale del entrenamiento. Residuos e intervalos vienen de
`comun.ModeloFAR`.

Forma común con KO y CCA: Psi = sum a_j (x) b_j, un par por (rezago, componente), con
b = v_j / sqrt(lambda_j) en el bloque del rezago y a = sum_l A_i[l, j] sqrt(lambda_j) v_l.
`pesos_` es (d * nrez, G * nrez), con los bloques en el orden de `rezagos_`; `cargas_`,
(d * nrez, G). `importancia_` = `autovalores_` = todos los lambda_j.

Funciones
---------
- `ajustar_bosq(X, dominio, ...)`: construye y ajusta un `FARBosq` en un paso.

Clases
------
- `FARBosq`: FAR de Bosq con FPCA truncada; un rezago (Yule-Walker) o varios (MCO). Hereda de
  `ModeloFAR`.
    - `ajustar(X)`: estima la media, la FPCA, el truncamiento y el operador con el entrenamiento.
    - `proyectar(X)`: calcula los scores de las curvas en las autofunciones de entrenamiento.
    - `reconstruir(xi)`: reconstruye las curvas a partir de sus scores.
    - `predecir_scores(X, ...)`: pronostica los scores, iterado a h pasos, desde cada origen.
    - `predecir(X, ...)`: pronostica las curvas, iterado a h pasos, desde cada origen.
    - `radio_espectral()`: calcula el radio espectral de la matriz compañera.
    - `nucleo(...)`: devuelve el núcleo psi_i(τ, s) de un rezago en la grilla.
    - `error_reconstruccion(X)`: calcula el error L2 relativo de reconstruir X con d componentes.
"""

from __future__ import annotations

import numpy as np

from ..comun import (ModeloFAR, bloques_de_validacion, criterio_componentes, curvas,
                     horizontes_validacion, seleccionar_por_validacion)
from .seleccion import componentes_por_varianza

__all__ = ["FARBosq", "ajustar_bosq"]


class FARBosq(ModeloFAR):
    """FAR de Bosq con FPCA truncada; un rezago (Yule-Walker) o varios (MCO).

    Implementa el contrato `ModeloFAR`; la descomposición común Psi = sum_j a_j (x) b_j se describe
    en el módulo.

    Modelo
    ------
    Autorregresivo funcional de orden p (Bosq, 2000):
        X_t - mu = sum_{i en rezagos} Psi_i (X_{t-i} - mu) + eps_t.
    Con las curvas proyectadas en las d primeras autofunciones de C_0 queda un VAR sobre los
    scores, xi_t = sum_i A_i xi_{t-i} + e_t, y psi_i(τ, s) = v(τ)' A_i v(s).

    Supuestos
    ---------
    - El proceso es estacionario y de segundo orden (E||X_t||² finito); en la práctica, radio
      espectral < 1.
    - Los errores eps_t son curvas de media cero, no correlacionadas entre sí ni con el pasado.
    - Todas las curvas están observadas sin faltantes en la misma grilla, a intervalos regulares de
      tiempo.
    - Lo que se puede predecir vive en las direcciones de mayor varianza de X_t: la FPCA no mira la
      predicción.

    Parámetros del modelo
    ---------------------
    - mu (`mu_`), autofunciones v_j (`autofunciones_`) y autovalores lambda_j (`autovalores_`).
    - A_i (`A_`), una matriz (d, d) por rezago.
    - d (`d_`), el truncamiento, que regulariza la inversa no acotada de C_0.

    Ajuste
    ------
    FPCA de las curvas de entrenamiento por SVD, elección de d según `componentes` y estimación de
    A: Yule-Walker, A = C_1 Lambda^{-1}, si `rezagos` es [1]; MCO de xi_t sobre los scores apilados
    si hay más rezagos.

    Parámetros
    ----------
    dominio : Dominio o array-like (G,)
        Grilla y pesos de cuadratura.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    componentes : int, float o "prediccion", por defecto 'prediccion'
        int, d fijo; float en (0, 1], proporción de varianza explicada; "prediccion", el d de menor
        RMSE_F en validación hacia adelante.
    max_componentes : int o None, por defecto None
        Tope de d en "varianza" y "prediccion"; None es G.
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
    autofunciones_ : np.ndarray (d, G)
        Autofunciones v_j, ortonormales en L2.
    autovalores_ : np.ndarray
        Todos los lambda_j (= `importancia_`).
    scores_ : np.ndarray (T, d)
        Scores de entrenamiento.
    A_ : dict[int, np.ndarray (d, d)]
        Matriz de coeficientes por rezago.
    estimador_ : str
        "yule_walker" o "mco"; lo fijan los rezagos.
    error_reconstruccion_ : float
        Error L2 relativo de la FPCA en entrenamiento.
    condicion_ : float
        lambda_1 / lambda_d: qué tan mal condicionada queda la inversa.

    Restricciones
    -------------
    - `componentes`: int >= 1, float en (0, 1] o "prediccion"; `max_componentes` >= 1 (ValueError).
    - 0 < frac_val < 1, pliegues >= 1 y horizontes enteros >= 1 (ValueError).
    - d no puede superar el rango numérico de las curvas centradas; con MCO, además, d * nrez < T -
      m - 1.
    """

    metodo = "bosq"
    _parametros = ("d",)

    def __init__(self, dominio, rezagos=1, componentes="prediccion", *,
                 max_componentes: int | None = None, frac_val: float = 0.2, pliegues: int = 1,
                 h_val=1, pliegue=None):
        """Valida la configuración y fija el estimador según los rezagos.

        Parámetros
        ----------
        Los de la clase (ver `FARBosq`).

        Restricciones
        -------------
        - ValueError si `componentes`, `max_componentes` o la validación no son válidos (ver la
          clase).
        """
        super().__init__(dominio, None, rezagos)
        self._criterio = criterio_componentes(componentes)
        if max_componentes is not None and max_componentes < 1:
            raise ValueError("max_componentes debe ser >= 1.")
        hs = horizontes_validacion(h_val)                          # uno o varios h
        h_val = hs[0] if len(hs) == 1 else hs
        bloques_de_validacion(100, frac_val, pliegues)            # valida frac_val y pliegues
        self.componentes = componentes
        self.max_componentes = None if max_componentes is None else int(max_componentes)
        self._validacion = dict(frac_val=float(frac_val), pliegues=int(pliegues), h_val=h_val)
        self._pliegue = pliegue
        self.estimador_ = "yule_walker" if self.rezagos_ == [1] else "mco"
        self.mu_ = self.d_ = self.A_ = None

    # ---------- ajuste ----------
    def ajustar(self, X, exogenas=None) -> "FARBosq":
        """Estima media, FPCA, truncamiento y operador con el entrenamiento.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
        exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
            Variables exógenas de los mismos días que X (ver `comun.exogenas`).

        Devuelve
        --------
        FARBosq
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - T > m + 2; d entre 1 y el rango de las curvas; con MCO, d * nrez < T - m - 1
          (ValueError).
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        G = self.tau.size
        X = curvas(X, G)
        T, L, m = X.shape[0], self.rezagos_, self.m
        if T <= m + 2:
            raise ValueError(f"Muy pocas curvas (T={T}) para rezago máximo {m}.")
        self.X_ent_, self._seleccion = X, None
        self.mu_ = X.mean(axis=0)
        raiz_w = np.sqrt(self.w)
        U = self._regresion(X, exogenas)                          # sin el efecto de las exógenas
        Z = (U - self.mu_) * raiz_w                               # L2 -> euclidiana
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        self.autovalores_ = self.importancia_ = s**2 / T          # todos los lambda_j
        tope = min(T - 2, G) if self.estimador_ == "yule_walker" else s.size
        tope = min(tope, max(1, int(np.sum(s > 1e-10 * s[0]))))  # rango numérico, como FARGrilla._rango
        d = self._elegir_d(X, s, tope)
        if not 1 <= d <= tope:
            raise ValueError(f"d={d} fuera de [1, {tope}] para T={T}, G={G}.")
        if self.estimador_ == "mco" and d * len(L) >= T - m - 1:
            raise ValueError(f"d={d} componentes x {len(L)} rezagos exceden las "
                             f"{T - m} observaciones; bajar componentes o rezagos.")
        Vt = Vt[:d]
        Vt = Vt * np.sign(Vt[np.arange(d), np.abs(Vt).argmax(axis=1)])[:, None]
        self.d_ = d
        lam = self.autovalores_[:d]
        self.autofunciones_ = Vt / raiz_w                         # (d, G)
        self.scores_ = Z @ Vt.T                                   # (T, d)
        if self.estimador_ == "yule_walker":
            self.A_ = {1: self._yule_walker()}
        else:
            B = self._mco()
            self.A_ = {i: B[a * d:(a + 1) * d].T for a, i in enumerate(L)}
        raiz_l = np.sqrt(lam)
        self.pesos_ = np.zeros((d * len(L), G * len(L)))
        self.cargas_ = np.empty((d * len(L), G))
        for a, i in enumerate(L):
            self.pesos_[a * d:(a + 1) * d, a * G:(a + 1) * G] = self.autofunciones_ / raiz_l[:, None]
            self.cargas_[a * d:(a + 1) * d] = (self.A_[i] * raiz_l).T @ self.autofunciones_
        normas = np.sqrt((self.cargas_**2 * self.w).sum(axis=1))
        self.direcciones_ = self.cargas_ / np.where(normas > 0, normas, 1.0)[:, None]
        self.n_obs_ = (T, T - m)
        self.sigma_ = self._covarianza(self.scores_[m:] - self._iterar_scores(self.scores_, 1)[:-1])
        self.error_reconstruccion_ = self.error_reconstruccion(U)
        self.condicion_ = float(lam[0] / lam[-1])
        return self

    def _elegir_d(self, X, s, tope: int) -> int:
        """Número de componentes según el criterio.

        Con "prediccion" deja también la `Seleccion`.

        Parámetros
        ----------
        X : np.ndarray (T, G)
            Curvas de entrenamiento.
        s : np.ndarray
            Valores singulares de las curvas centradas.
        tope : int
            Mayor d admisible.

        Devuelve
        --------
        int
            d elegido; con criterio "fijo" se devuelve sin recortar y lo valida `ajustar`.

        Restricciones
        -------------
        - ValueError si con "prediccion" ningún d es ajustable.
        """
        if self._criterio == "fijo":
            return int(self.componentes)
        if self._criterio == "varianza":
            d, _ = componentes_por_varianza(s, float(self.componentes), self.max_componentes)
            return min(d, tope)
        v = self._validacion
        d, self._seleccion = seleccionar_por_validacion(
            X, self.dominio, lambda c: FARBosq(self.dominio, self.rezagos_, int(c)),
            range(1, min(self.max_componentes or self.tau.size, tope) + 1), "prediccion",
            ("d",), v["frac_val"], v["pliegues"], v["h_val"], self._pliegue, self.exo_ent_)
        return int(d)

    def _yule_walker(self) -> np.ndarray:
        """A = C_1 Lambda^{-1}: xi_{t+1} ≈ A xi_t, con C_1 = Cov(xi_{t+1}, xi_t).

        Devuelve
        --------
        np.ndarray (d, d)
            Matriz de coeficientes del rezago 1.

        Restricciones
        -------------
        - Al menos 2 curvas (ValueError) y autovalores positivos en las d componentes.
        - Aprovecha que C_0 es diagonal en los scores.
        """
        xi = self.scores_
        if xi.shape[0] <= 1:
            raise ValueError("Muy pocas curvas de entrenamiento.")
        origen, destino = xi[:-1], xi[1:]
        C_1 = destino.T @ origen / origen.shape[0]
        return C_1 / self.autovalores_[:self.d_][None, :]          # C_0 diagonal

    def _mco(self) -> np.ndarray:
        """Coeficientes por MCO: xi_{t+1} sobre [xi_{t+1-i}], i en `rezagos_`.

        Devuelve
        --------
        np.ndarray (d * nrez, d)
            Coeficientes, por bloques en el orden de `rezagos_`.

        Restricciones
        -------------
        - Más ecuaciones que regresores, T - m > d * nrez (ValueError).
        - Sin intercepto: los scores están centrados en el entrenamiento.
        """
        xi, L, m = self.scores_, self.rezagos_, self.m
        origenes = np.arange(m - 1, xi.shape[0] - 1)
        if origenes.size <= self.d_ * len(L):
            raise ValueError("Muy pocas curvas de entrenamiento.")
        Z = np.hstack([xi[origenes + 1 - i] for i in L])
        B, *_ = np.linalg.lstsq(Z, xi[origenes + 1], rcond=None)
        return B

    def _clon(self) -> "FARBosq":
        """Copia sin ajustar con la misma configuración (la regla, no el d resuelto).

        Devuelve
        --------
        FARBosq
            Modelo nuevo, listo para `ajustar`.

        Restricciones
        -------------
        - Comparte el `Dominio` y el `pliegue` con el original.
        """
        return FARBosq(self.dominio, self.rezagos_, self.componentes,
                       max_componentes=self.max_componentes, pliegue=self._pliegue,
                       **self._validacion)

    def _replica(self) -> "FARBosq":
        """Copia sin ajustar con el d ya resuelto, para `residuos_validacion`.

        Devuelve
        --------
        FARBosq
            Modelo nuevo con `componentes = d_`.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return FARBosq(self.dominio, self.rezagos_, self.d_)

    def _estimador(self) -> str:
        """Nombre del estimador del operador, para `resumen`.

        Devuelve
        --------
        str
            "yule_walker" o "mco".

        Restricciones
        -------------
        - Sólo descriptivo.
        """
        return self.estimador_

    def _resumen_propio(self) -> dict:
        """Entradas de `resumen` propias de Bosq.

        Devuelve
        --------
        dict
            {"condicion": lambda_1 / lambda_d}.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        return {"condicion": self.condicion_}

    # ---------- coordenadas ----------
    def proyectar(self, X) -> np.ndarray:
        """Scores de las curvas en las autofunciones de entrenamiento.

        Parámetros
        ----------
        X : array-like (n, G)
            Curvas en la grilla del modelo.

        Devuelve
        --------
        np.ndarray (n, d)
            xi_j = <X - mu, v_j>.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        """
        X = curvas(X, self.tau.size)
        return ((X - self.mu_) * self.w) @ self.autofunciones_.T

    def reconstruir(self, xi) -> np.ndarray:
        """Curvas a partir de sus scores.

        Parámetros
        ----------
        xi : array-like (n, d) o (d,)
            Scores.

        Devuelve
        --------
        np.ndarray (n, G)
            mu + sum_j xi_j v_j.

        Restricciones
        -------------
        - El modelo debe estar ajustado y la última dimensión ser d.
        """
        return self.mu_ + np.atleast_2d(xi) @ self.autofunciones_

    # ---------- pronostico ----------
    def _iterar_scores(self, xi, h: int) -> np.ndarray:
        """Autorregresión iterada h pasos sobre los scores.

        Parámetros
        ----------
        xi : np.ndarray (n, d)
            Scores de un bloque contiguo.
        h : int
            Número de pasos.

        Devuelve
        --------
        np.ndarray (n - m + 1, d)
            Scores pronosticados, un origen por fila.

        Restricciones
        -------------
        - Al menos m filas (ValueError).
        """
        S = self._estado(xi)
        for _ in range(h):
            nuevo = sum(S[:, i - 1] @ self.A_[i].T for i in self.rezagos_)
            S = np.concatenate([nuevo[:, None], S[:, :-1]], axis=1)
        return S[:, 0]

    def predecir_scores(self, X, h: int = 1, exogenas=None) -> np.ndarray:
        """Scores del pronóstico iterado a h pasos desde cada origen con historia completa.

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
        np.ndarray (n - m + 1, d)
            Scores pronosticados (de X sin el efecto de las exógenas), un origen por fila.

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - `h` >= 1 (ValueError).
        - Se necesitan al menos m curvas de historia (ValueError).
        """
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        U, _ = self._separar_exogenas(curvas(X, self.tau.size), h, exogenas)
        return self._iterar_scores(self.proyectar(U), h)

    def predecir(self, X, h: int = 1, exogenas=None) -> np.ndarray:
        """Pronóstico iterado a h pasos desde cada origen con historia completa.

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
            La fila k pronostica la curva h pasos después de X[k + m - 1].

        Restricciones
        -------------
        - Las de `predecir_scores`: modelo ajustado, h >= 1 y al menos m curvas.
        - El pronóstico vive en mu más el espacio de las d autofunciones.
        """
        scores = self.predecir_scores(X, h, exogenas)
        return self.reconstruir(scores) if exogenas is None else (
            self.reconstruir(scores) + self.efecto_exogenas(exogenas)[self.m - 1 + h:])

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        """Radio espectral de la matriz compañera (d m x d m).

        Devuelve
        --------
        float
            Mayor módulo de los autovalores; < 1 si el modelo es estable.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        """
        d, m = self.d_, self.m
        C = np.zeros((d * m, d * m))
        for i, A in self.A_.items():
            C[:d, (i - 1) * d:i * d] = A
        C[d:, :-d] = np.eye(d * (m - 1))
        return float(np.max(np.abs(np.linalg.eigvals(C))))

    def nucleo(self, rezago: int | None = None) -> np.ndarray:
        """Núcleo psi_i(τ, s) del rezago i en la grilla.

        Parámetros
        ----------
        rezago : int o None, por defecto None
            Rezago del núcleo; None usa el primero de `rezagos_`.

        Devuelve
        --------
        np.ndarray (G, G)
            Fila τ (curva pronosticada), columna s (curva de origen).

        Restricciones
        -------------
        - El modelo debe estar ajustado (RuntimeError).
        - ValueError si `rezago` no está en `rezagos_`.
        """
        if self.A_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = self.rezagos_[0] if rezago is None else int(rezago)
        if i not in self.A_:
            raise ValueError(f"rezago {i} no esta en {self.rezagos_}.")
        return self.autofunciones_.T @ self.A_[i] @ self.autofunciones_

    def error_reconstruccion(self, X) -> float:
        """Error L2 relativo de reconstruir X con d componentes.

        Parámetros
        ----------
        X : array-like (n, G)
            Curvas en la grilla del modelo.

        Devuelve
        --------
        float
            Raíz de sum ||X - X̂||² / sum ||X - mu||²; 0 es reconstrucción exacta.

        Restricciones
        -------------
        - El modelo debe estar ajustado.
        - No está definido si todas las curvas son iguales a mu.
        """
        X = curvas(X, self.tau.size)
        R = X - self.reconstruir(self.proyectar(X))
        num = np.sum(R**2 * self.w, axis=1).sum()
        den = np.sum((X - self.mu_) ** 2 * self.w, axis=1).sum()
        return float(np.sqrt(num / den))


def ajustar_bosq(X, dominio, rezagos=1, componentes="prediccion", exogenas=None,
                 **validacion) -> FARBosq:
    """Construye y ajusta un `FARBosq` en un paso.

    Equivale a `FARBosq(dominio, rezagos, componentes, **validacion).ajustar(X, exogenas)`.

    Parámetros
    ----------
    X : array-like (T, G)
        Curvas ya representadas sobre la grilla de `dominio`, sólo entrenamiento.
    dominio : Dominio o array-like (G,)
        Grilla y pesos de cuadratura.
    rezagos : int o iterable de int, por defecto 1
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    componentes : int, float o "prediccion", por defecto 'prediccion'
        Regla de truncamiento (ver `FARBosq`).
    exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
        Variables exógenas de los mismos días que X.
    **validacion : dict
        max_componentes, frac_val, pliegues, h_val y pliegue.

    Devuelve
    --------
    FARBosq
        Modelo ajustado.

    Restricciones
    -------------
    - Las de `FARBosq` y `FARBosq.ajustar`.
    """
    return FARBosq(dominio, rezagos, componentes, **validacion).ajustar(X, exogenas)
