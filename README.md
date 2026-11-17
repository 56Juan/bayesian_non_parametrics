# Mezcla de Probit Stick-Breaking para Series de Tiempo Funcionales (PSBPM-FD)

Este repositorio implementa la predicción de series de tiempo funcionales mediante un **modelo de mezclas de Probit Stick-Breaking Process**, extensión de Chung & Dunson (2009) al caso en que las observaciones son curvas. El **muestreo MCMC ocurre en MATLAB** y el paquete Python genera los datos, prepara la representación funcional, consume las trazas y evalúa las predicciones. Las etapas se acoplan por archivos en disco.

## Modelo
Cada curva se representa por sus scores de **componentes principales funcionales (FPCA)**, y la ley condicional de cada score dado el estado rezagado es una mezcla de regresiones normales cuyos pesos dependen de ese estado.

**Expansión truncada de la curva:**  
`X_t(τ) ≈ μ(τ) + Σ_m ξ_tm v_m(τ)`

**Estado rezagado (orden q):**  
`z_t = (ξ_{t-1}, ..., ξ_{t-q})`

**Independencia condicional entre componentes:**  
`f(ξ_t ∣ z_t) = Π_m f(ξ_tm ∣ z_t)`

**Mezcla de regresiones normales por componente:**  
`f(ξ_tm ∣ z_t) = Σ_h π_hm(z_t) N(ξ_tm ; β_0,hm + z_tᵀ β_hm, ν_hm⁻¹)`

**Pesos probit stick-breaking:**  
`π_hm(z) = Φ(η_hm(z)) Π_{l<h} [1 − Φ(η_lm(z))]`  
`η_hm(z) = α_hm − Σ_j ρ_hmj |z_j − Γ_hmj|`

La ley predictiva puede cambiar de régimen, ser heterocedástica o multimodal según el estado del proceso. La especificación completa, los hiperparámetros y el esquema de inferencia están en la tesis ([`reports/Tesis.pdf`](reports/Tesis.pdf)).

## Flujo de trabajo
Cada corrida es una carpeta de `notebooks/` con cuatro o cinco notebooks y un paso MATLAB.

| Paso | Archivo | Qué hace |
|---|---|---|
| 1 | `NNN_01_*.ipynb` | Datos, representación funcional, FPCA y contrato (`hyperparameters.json`) |
| 2 | `psbp_fd_iteracion.m` | Entrena con `psbp_train.m` y escribe las trazas `.mat` |
| 3 | `NNN_03_convergencia.ipynb` | Convergencia de las cadenas |
| 4 | `NNN_04_evaluacion.ipynb` | Predictiva y diez métricas en ventana móvil |
| 5 | `NNN_05_comparacion.ipynb` | Comparación contra FAR y Random Forest |
| 6 | `NNN_06_opciones.ipynb` | Comportamientos predictivos como opciones de pronóstico |

Las diez métricas se reparten en dos bloques: puntual (Bloque A) y distribucional/intervalos (Bloque B).

## Estructura del Repositorio
```
model_psbp_fd/
├── model_psbp_fd/
│   ├── pipelines/             # Generadores de simulación y contrato de artefactos
│   ├── functions_models/      # Representación funcional, FPCA y estandarizador
│   ├── models/                # Trazas → predictiva → curvas
│   ├── fit/                   # Métricas, ventana móvil, convergencia, comparación
│   ├── graphics/              # Figuras
│   └── utils/                 # Rutas, cuadratura, álgebra lineal, trazas
│
├── notebooks/
│   ├── simulaciones/
│   └── reales/
│
├── data/                      # Datos (reales y simulados)
│   ├── reales/
│   └── simulaciones/
│
├── artefact/                  # Contratos y trazas MCMC (.mat)
│   ├── reales/
│   └── simulaciones/
│
├── reports/                   # Figuras y tablas por corrida
│   ├── reales/
│   ├── simulaciones/
│   ├── Tesis.pdf              # Tesis compilada
│   └── PRESENTACION_TESIS.pptx
│
├── references/                # Código y notas de referencia de Chung & Dunson
├── tests/                     # Pruebas (pytest)
│
├── environment.yml            # Configuración de entorno
├── pyproject.toml             # Configuración del proyecto
└── README.md                  # Documento principal
```

### Aplicación

Se evalúa sobre **escenarios simulados** (TAR, GARCH y multimodalidad) y sobre **datos reales**: tráfico I-94, precio SA1, PM2.5, Beijing, eólica SMARD y BTC. Los comparadores son FAR (autorregresión funcional) y Random Forest.

## Documentos

- **Tesis:** [`reports/Tesis.pdf`](reports/Tesis.pdf).
- **Presentación:** [`reports/PRESENTACION_TESIS.pptx`](reports/PRESENTACION_TESIS.pptx).

## Extra

Este repositorio tiene la finalidad de documentar mi proyecto de tesis. Requiere **Python ≥ 3.11** (`pip install -e .` desde la raíz) y MATLAB por separado para ejecutar los `.m`. No sigue un formato estándar de documentación, por lo que **no se incluyeron módulos de ETL ni pipelines de validación de datos**.
