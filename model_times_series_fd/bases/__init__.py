from .bsplines import BaseBSpline
from .fourier import BaseFourier
from .splinets import BaseSplinet
from .suavizado import Suavizador, elegir_K
from .tramos import BaseTramos
from .wavelets import BaseWavelet

__all__ = [
    "Suavizador", "elegir_K", "BaseBSpline", "BaseFourier",
    "BaseSplinet", "BaseWavelet", "BaseTramos",
]
