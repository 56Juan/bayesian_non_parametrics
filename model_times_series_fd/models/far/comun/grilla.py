"""Base de los FAR cuyo operador de rango k se estima en la grilla (Kargin-Onatski, CCA).

Coordenadas z_t = (X_t - mu) sqrt(w), en las que el producto L2 es el euclidiano. Con
rezagos, el estado es S_t = [z_{t+1-i}]_{i en rezagos}, apilado en ese orden. Momentos, sólo
con entrenamiento:

    Gamma = sum_t S_t S_t' / n_s          (todos los estados con historia completa)
    F     = sum_t z_{t+1} S_t' / (n_s - 1)

Con un rezago son Gamma = Z'Z/n y F = Z_{t+1}'Z_t/(n-1): la C_0 y la D de Bosq
(`far_bosq.far`), con la notación Gamma y F de Kargin y Onatski. Cada método da pesos
B (dim, k) y cargas A (G, k); el operador es Psi = A B' = sum_j a_j (x) b_j y el núcleo en la
grilla, psi(tau_i, s_j) = Psi_ij / (sqrt(w_i) sqrt(w_j)).

k se recorta al rango numérico de F (`_rango`): con curvas representadas en una base de K
funciones el rango es a lo más K, y más allá no hay señal (en la CCA, los b_j serían
direcciones arbitrarias del núcleo). `d_` es el k efectivo.

`sigma_` (G, G) es la covarianza de los residuos a un paso del entrenamiento en las coordenadas
z; `n_obs_` = (T, T - m). `ajustar(X, seleccion)` guarda la `Seleccion` de `seleccionar_factores`
o `seleccionar_canonico`; sin ella, `seleccion_` evalúa el k fijo con la validación hacia
adelante por defecto (frac_val 0.2, un pliegue, h = 1).

Funciones
---------
- `raiz_inversa(S, ...)`: calcula S^{-1/2} de una matriz simétrica semidefinida positiva.
- `fijar_signo(V)`: deja positiva la entrada de mayor módulo de cada columna.

Clases
------
- `FARGrilla`: base de los FAR cuyo operador de rango k se estima en la grilla (KO y CCA).
    - `ajustar(X, ...)`: estima la media, los momentos, el operador y la covarianza de residuos.
    - `predecir(X, ...)`: pronostica, iterado a h pasos, desde cada origen con historia completa.
    - `radio_espectral()`: calcula el radio espectral de la matriz compañera.
    - `nucleo(...)`: devuelve el núcleo psi_i(τ, s) de un rezago en la grilla.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from .interfaz import ModeloFAR, curvas

__all__ = ["FARGrilla", "raiz_inversa", "fijar_signo"]


def raiz_inversa(S, rtol: float = 1e-10) -> np.ndarray:
    """Raíz inversa S^{-1/2} de una matriz simétrica semidefinida positiva.

    Usa `eigh`; las direcciones con autovalor bajo rtol * máximo se descartan (seudoinversa).

    Parámetros
    ----------
    S : np.ndarray (q, q)
        Matriz simétrica, p. ej. una covarianza regularizada.
    rtol : float, por defecto 1e-10
        Umbral relativo al mayor autovalor.

    Devuelve
    --------
    np.ndarray (q, q)
        S^{-1/2}, simétrica.

    Restricciones
    -------------
    - ValueError si ningún autovalor es positivo.
    - No valida la simetría: `eigh` usa sólo el triángulo inferior.
    """
    e, U = np.linalg.eigh(S)
    util = e > rtol * max(float(e[-1]), 0.0)
    if not util.any():
        raise ValueError("Covarianza nula: no hay variabilidad que usar.")
    return (U[:, util] / np.sqrt(e[util])) @ U[:, util].T


def fijar_signo(V) -> np.ndarray:
    """Columnas de V con su entrada de mayor módulo positiva.

    Hace determinista el signo de las direcciones que salen de una SVD.

    Parámetros
    ----------
    V : np.ndarray (q, k)
        Direcciones, una por columna.

    Devuelve
    --------
    np.ndarray (q, k)
        Las mismas columnas, con el signo fijado.

    Restricciones
    -------------
    - Una columna nula queda igual. No se admiten NaN.
    """
    s = np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
    return V * np.where(s == 0, 1.0, s)


class FARGrilla(ModeloFAR):
    """Base de los FAR cuyo operador de rango k se estima en la grilla (KO y CCA).

    Clase abstracta: las subclases definen `_operador()` y `_clon()`. Coordenadas, momentos y
    recorte de k se describen en el módulo.

    Modelo
    ------
    FAR(p) con operador de rango reducido, Psi = sum_{j<=k} a_j (x) b_j: cada factor <S_t, b_j> del
    estado (la curva de hoy y sus rezagos) aporta la curva a_j al pronóstico.

    Supuestos
    ---------
    - El proceso es estacionario y de segundo orden (E||X_t||² finito); en la práctica, radio
      espectral < 1.
    - Los errores eps_t son curvas de media cero, no correlacionadas entre sí ni con el pasado.
    - Todas las curvas están observadas sin faltantes en la misma grilla, a intervalos regulares de
      tiempo.
    - La dependencia relevante para predecir se resume en pocas direcciones (k pequeño).

    Parámetros del modelo
    ---------------------
    - mu, la curva media; b_j (`pesos_`) y a_j (`cargas_`), j = 1..k.
    - k, el rango, y la regularización propia de cada método.

    Ajuste
    ------
    Con el entrenamiento se calculan los momentos Gamma y F; cada método resuelve su problema de
    autovalores regularizado y se conservan las k primeras direcciones.

    Parámetros
    ----------
    tau : array-like (G,) o Dominio
        Grilla de τ, o el `Dominio` que ya trae su ponderación.
    k : int
        Rango del operador; se recorta al rango numérico de F.
    rezagos : int o iterable de int
        Rezagos del modelo: un entero p usa 1..p; una lista, sólo ésos.
    pesos_tau : array-like (G,) o None
        Ponderación no negativa de las regiones de τ; None es uniforme.

    Atributos
    ---------
    mu_ : np.ndarray (G,)
        Curva media de entrenamiento.
    d_ : int
        Rango efectivo.
    pesos_ : np.ndarray (d, G * nrez)
        Pesos b_j, por bloques en el orden de `rezagos_`.
    cargas_, direcciones_ : np.ndarray (d, G)
        Cargas a_j, y las mismas con norma L2 uno.
    importancia_ : np.ndarray
        Importancia de todas las direcciones, de mayor a menor.
    B_ : np.ndarray (G * nrez, G)
        Matriz que lleva el estado (fila) a la curva siguiente: Psi'.
    sigma_, n_obs_ : np.ndarray (G, G), tuple[int, int]
        Covarianza de los residuos a un paso y (T, ecuaciones).

    Restricciones
    -------------
    - `k` >= 1 (ValueError) y pesos de cuadratura positivos.
    - Se necesitan más de m + 2 curvas para ajustar.
    """

    _parametros = ("k", "alpha")
    _memoria = None         # dict que comparten los candidatos de un selector (ver `_recordar`)

    def __init__(self, tau, k: int, rezagos, pesos_tau):
        """Valida k y guarda la configuración común.

        Parámetros
        ----------
        Los de la clase (ver `FARGrilla`).

        Restricciones
        -------------
        - ValueError si `k` < 1, o si los rezagos o los pesos no son válidos.
        """
        if k < 1:
            raise ValueError("k debe ser >= 1.")
        super().__init__(tau, pesos_tau, rezagos)
        self.k = int(k)
        self.mu_ = self.B_ = None

    # ---------- ajuste ----------
    def ajustar(self, X, seleccion=None, exogenas=None):
        """Ajusta el modelo: media, momentos, operador y covarianza de residuos.

        Parámetros
        ----------
        X : array-like (T, G)
            Curvas de entrenamiento en orden temporal, sin huecos, una por fila.
        seleccion : Seleccion o None, por defecto None
            La elección de hiperparámetros con que se construyó el modelo; None lo marca como
            "fijo".
        exogenas : pd.DataFrame o array-like (T, q) o None, por defecto None
            Variables exógenas de los mismos días que X (ver `comun.exogenas`).

        Devuelve
        --------
        FARGrilla
            El mismo modelo, ajustado.

        Restricciones
        -------------
        - Sólo debe recibir curvas de entrenamiento: con filas de prueba habría look-ahead.
        - T > m + 2 (ValueError) y G puntos por curva.
        - X debe tener G columnas y ningún NaN; los NaN no se validan.
        """
        X = curvas(X, self.tau.size)
        if X.shape[0] <= self.m + 2:
            raise ValueError("Muy pocas curvas para estos rezagos.")
        self.X_ent_ = X
        self.mu_ = X.mean(axis=0)
        self._raiz_w = np.sqrt(self.w)
        self._Z = (self._regresion(X, exogenas) - self.mu_) * self._raiz_w
        self.B_ = self._operador()
        self.n_obs_ = (X.shape[0], X.shape[0] - self.m)
        self.sigma_ = self._covarianza(self.residuos(X, exogenas=self.exo_ent_) * self._raiz_w)
        self._seleccion = seleccion
        self._criterio = "fijo" if seleccion is None else seleccion.criterio
        return self

    @abstractmethod
    def _operador(self) -> np.ndarray:
        """Estima el operador a un paso; deja pesos, cargas e importancia.

        Devuelve
        --------
        np.ndarray (G * nrez, G)
            La matriz `B_`.

        Restricciones
        -------------
        - Requiere `_Z` y `_raiz_w`, que deja `ajustar`.
        """

    def _recordar(self, clave, calcular):
        """`calcular()`, o lo ya calculado por otro candidato del mismo selector.

        Parámetros
        ----------
        clave : tuple
            Lo que distingue al cálculo, además del largo del entrenamiento; sin k.
        calcular : callable
            Función sin argumentos.

        Devuelve
        --------
        object
            El resultado, que no se debe modificar.

        Restricciones
        -------------
        - Los candidatos que comparten `_memoria` deben tener los mismos datos y rezagos.
        """
        if self._memoria is None:
            return calcular()
        clave = (self._Z.shape[0], *clave)
        if clave not in self._memoria:
            self._memoria[clave] = calcular()
        return self._memoria[clave]

    def _momentos(self) -> tuple[np.ndarray, np.ndarray]:
        """Momentos de entrenamiento en coordenadas z.

        Devuelve
        --------
        tuple[np.ndarray, np.ndarray]
            (Gamma, F): covarianza del estado (G * nrez, G * nrez) y covarianza cruzada
            Cov(z_{t+1}, estado_t) (G, G * nrez).

        Restricciones
        -------------
        - Al menos 3 estados con historia completa (ValueError).
        """
        Z, m = self._Z, self.m
        orig = np.arange(m - 1, Z.shape[0])
        S = np.hstack([Z[orig + 1 - i] for i in self.rezagos_])
        n_s = S.shape[0]
        if n_s - 1 < 2:
            raise ValueError("Muy pocas curvas de entrenamiento.")
        return S.T @ S / n_s, Z[m:].T @ S[:n_s - 1] / (n_s - 1)

    @staticmethod
    def _rango(F, rtol: float = 1e-10) -> int:
        """Rango numérico de F: valores singulares sobre rtol * el mayor.

        Parámetros
        ----------
        F : np.ndarray (G, G * nrez)
            Covarianza cruzada.
        rtol : float, por defecto 1e-10
            Umbral relativo al mayor valor singular.

        Devuelve
        --------
        int
            Rango, al menos 1.

        Restricciones
        -------------
        - F no puede tener NaN ni infinitos.
        """
        s = np.linalg.svd(F, compute_uv=False)
        return max(1, int(np.sum(s > rtol * s[0])))

    def _guardar(self, Bk, Ak, importancia) -> None:
        """Pasa pesos y cargas a la escala de las curvas y los guarda.

        Parámetros
        ----------
        Bk : np.ndarray (G * nrez, d)
            Pesos b_j en coordenadas z, uno por columna.
        Ak : np.ndarray (G, d)
            Cargas a_j en coordenadas z.
        importancia : array-like
            Importancia de todas las direcciones, de mayor a menor.

        Devuelve
        --------
        None
            Deja `d_`, `pesos_`, `cargas_`, `direcciones_` e `importancia_`.

        Restricciones
        -------------
        - Requiere `_raiz_w`, que deja `ajustar`.
        """
        raiz = np.tile(self._raiz_w, len(self.rezagos_))
        normas = np.linalg.norm(Ak, axis=0)
        self.d_ = Bk.shape[1]
        self.pesos_ = Bk.T / raiz
        self.cargas_ = Ak.T / self._raiz_w
        self.direcciones_ = self.cargas_ / np.where(normas > 0, normas, 1.0)[:, None]
        self.importancia_ = np.asarray(importancia, dtype=float)

    # ---------- pronostico ----------
    def predecir(self, X, h: int = 1, exogenas=None) -> np.ndarray:
        """Pronóstico iterado a h pasos desde cada origen con historia completa.

        Aplica `B_` h veces, cada vez sobre el pronóstico anterior.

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
        - El modelo debe estar ajustado (RuntimeError).
        - `h` >= 1 (ValueError).
        - Se necesitan al menos m curvas de historia (ValueError).
        - Las curvas deben tener G puntos en la misma grilla del modelo (ValueError).
        """
        if self.B_ is None:
            raise RuntimeError("Ajustar el modelo antes de predecir.")
        if h < 1:
            raise ValueError("h debe ser >= 1.")
        X = curvas(X, self.tau.size)
        U, efecto = self._separar_exogenas(X, h, exogenas)
        L, G = self.rezagos_, self.tau.size
        S = self._estado((U - self.mu_) * self._raiz_w)
        for _ in range(h):
            nuevo = sum(S[:, i - 1] @ self.B_[a * G:(a + 1) * G] for a, i in enumerate(L))
            S = np.concatenate([nuevo[:, None], S[:, :-1]], axis=1)
        return self.mu_ + S[:, 0] / self._raiz_w + efecto

    # ---------- diagnostico ----------
    def radio_espectral(self) -> float:
        """Radio espectral de la matriz compañera (G m x G m).

        Devuelve
        --------
        float
            Mayor módulo de los autovalores; < 1 si el modelo es estable.

        Restricciones
        -------------
        - El modelo debe estar ajustado. El costo crece como (G m)³.
        """
        G, m = self.tau.size, self.m
        C = np.zeros((G * m, G * m))
        for a, i in enumerate(self.rezagos_):
            C[:G, (i - 1) * G:i * G] = self.B_[a * G:(a + 1) * G].T
        C[G:, :-G] = np.eye(G * (m - 1))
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
        if self.B_ is None:
            raise RuntimeError("Ajustar el modelo antes de pedir el nucleo.")
        i = self.rezagos_[0] if rezago is None else int(rezago)
        if i not in self.rezagos_:
            raise ValueError(f"rezago {i} no esta en {self.rezagos_}.")
        a, G = self.rezagos_.index(i), self.tau.size
        return self.B_[a * G:(a + 1) * G].T / np.outer(self._raiz_w, self._raiz_w)
