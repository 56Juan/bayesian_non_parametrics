"""Estimadores del FAR, un subpaquete independiente por método.

far_bosq   FPCA truncada (Bosq): FARBosq, ajustar_bosq.
far_ko     factores predictivos (Kargin y Onatski): FactoresPredictivos.
far_cca    correlación canónica funcional (Leurgans, Moyeed y Silverman): FARCanonico.
comun      contrato `ModeloFAR` y piezas compartidas.

Cada método importa sólo de `comun`, nunca de otro método, y este archivo no importa los
subpaquetes: usar uno no carga los otros.
"""
