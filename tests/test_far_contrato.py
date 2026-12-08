"""El contrato de `models.far`: cada método es un subpaquete que se usa solo, y a cualquier
modelo le basta definir `ajustar` y `predecir` para tener residuos e intervalos."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from model_times_series_fd.models.far.comun import ModeloFAR, curvas

RAIZ = Path(__file__).resolve().parents[1]
PAQUETE = "model_times_series_fd.models.far"


@pytest.mark.parametrize("metodo", ["far_bosq", "far_ko", "far_cca"])
def test_cada_metodo_se_importa_sin_los_otros(metodo):
    codigo = (f"import importlib, sys; importlib.import_module('{PAQUETE}.{metodo}'); "
              f"print(' '.join(m for m in sys.modules if m.startswith('{PAQUETE}.')))")
    rutas = [str(RAIZ)] + [r for r in os.environ.get("PYTHONPATH", "").split(os.pathsep) if r]
    salida = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True,
                            text=True, check=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(rutas)}).stdout
    assert {m.split(".")[3] for m in salida.split()} == {"comun", metodo}


class Persistencia(ModeloFAR):
    """Psi = I: pronostica la curva del origen a cualquier h."""

    def ajustar(self, X):
        self.X_ent_ = curvas(X, self.tau.size)
        return self

    def predecir(self, X, h=1, modo="iterado"):
        return curvas(X, self.tau.size)[self.m - 1:]

    def nucleo(self, rezago=None):
        return np.diag(1.0 / self.w)

    def radio_espectral(self):
        return 1.0

    def proporcion_explicada(self):
        return 1.0


def test_residuos_e_intervalos_salen_de_predecir():
    tau = np.linspace(0, 1, 11)
    X = np.cumsum(np.random.default_rng(0).standard_normal((40, tau.size)), axis=0)
    m = Persistencia(tau).ajustar(X)
    assert np.allclose(m.residuos(X), X[1:] - X[:-1])
    pred, li, ls = m.intervalos(X[-5:])
    assert np.array_equal(pred, X[-5:]) and np.all(li < pred) and np.all(pred < ls)
    assert Persistencia(tau, rezagos=[1, 3]).ajustar(X).residuos(X).shape == (X.shape[0] - 3, tau.size)


def test_sin_ajustar_o_predecir_no_hay_modelo():
    class SinPredecir(ModeloFAR):
        ajustar, nucleo = Persistencia.ajustar, Persistencia.nucleo
        radio_espectral = Persistencia.radio_espectral
        proporcion_explicada = Persistencia.proporcion_explicada

    with pytest.raises(TypeError):
        SinPredecir(np.linspace(0, 1, 5))
