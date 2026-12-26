# Mezcla de Proceso de Dirichlet Completamente Aleatorizado

Este repositorio implementa la estimación de densidades mediante un **modelo de mezclas de procesos de Dirichlet completamente aleatorizado**, utilizando el **algoritmo de slice sampling** propuesto por [Walker, 2007](ref.bib).

## Modelos
Se elaboraron dos versiones del modelo, que difieren en el kernel y en su medida base, pero siguen la **misma estructura de jerarquía aleatorizada**. Los datos se estandarizan antes de ajustar y los resultados se devuelven en la escala original.

**Kernels utilizados:**
- **Normal**: `y_i ∣ θ_i ∼ N(μ_i, σ_i²)`  
- **Laplace**: `y_i ∣ θ_i ∼ Laplace(μ_i, b_i)`

**Nivel de cluster:**  
`θ_i ∣ G ∼ G`

**Proceso de Dirichlet:**  
`G ∣ M, G_0 ∼ DP(M, G_0)`

**Parámetro de concentración:**  
`M ∼ Gamma(α_M, β_M)`

**Medida base `G_0`:**
- **Kernel Normal** (Normal-Inversa-Gamma): `σ² ∼ Inv-Gamma(a_0, b_0)`, `μ ∣ σ² ∼ N(μ_0, σ²/κ_0)`
- **Kernel Laplace**: `b ∼ Gamma(a_0, β_0)`, `μ ∣ b ∼ N(μ_0, b/κ_0)`

**Hiperparámetros de la medida base:**  

`μ_0 ∼ N(m_0, s_0²)`  
`κ_0 ∼ Gamma(α_κ, β_κ)`  
`a_0 ∼ Gamma(α_a, β_a)`  
`b_0 ∼ Gamma(α_b, β_b)` (kernel Normal) o `β_0 ∼ Gamma(α_β, β_β)` (kernel Laplace)

Los priors de `κ_0` y `a_0` están truncados a `[0.01, 100]` y `[0.5, 20]`.

## Estimación

- **Pesos**: stick-breaking con slice sampling. El número de componentes no es fijo: en cada iteración se crean los que hagan falta.
- **Componentes**: el kernel Normal usa Gibbs conjugado; el de Laplace no es conjugado y usa Metropolis-Hastings.
- **Hiperparámetros**: Gibbs para `M`, `μ_0`, `b_0` y `β_0`; Metropolis-Hastings en escala logarítmica para `κ_0` y `a_0`.
- **Resultado**: la densidad estimada con su **intervalo de credibilidad** del 95 %.

## Estructura del Repositorio
```
model_dpm/
├── model_dpm/
│   ├── graphics/              # Clases y módulos de gráficas
│   ├── models/                # Clases de los modelos DPM
│   ├── simulations/           # Clases y lógica de simulación
│   ├── utils/                 # Módulos de utilidades
│   └── __init__.py            # Imports internos del paquete
│
├── artefact/
│   ├── reales/
│   │   └── models/            # Modelos entrenados (objetos .pkl reutilizables)
│   └── simulaciones/
│       └── models/            # Modelos entrenados (objetos .pkl reutilizables)
│
├── data/                      # Datos (reales y/o simulados)
│   ├── reales/
│   └── simulaciones/
│
├── notebooks/
│   ├── simulaciones/
│   └── reales/
│
├── reports/
│   ├── simulaciones/
│   └── reales/
│
├── references/                # Documentos de referencia
│
├── versioning/                # Control experimental
│   ├── config.yaml
│   ├── experiment_registry.md
│   └── changelog.md
│
├── environment.yml            # Configuración de entorno
├── pyproject.toml             # Configuración del proyecto
├── ref.bib                    # Bibliografía formal
├── README.md                  # Documento principal
└── __init__.py                # Marca DPM como unidad lógica

```
## Aplicación

- **Simulaciones**: mezclas de normales y Laplace con distinta separación entre grupos, tres por kernel.
- **Datos reales**: salario mensual de 50 empleados ([Employee Salary Dataset, Kaggle](https://www.kaggle.com/datasets/prince7489/employee-salary-dataset)). Se estima su densidad con ambos kernels.

## Extra

No sigue un formato estándar de documentación, por lo que **no se incluyeron módulos de ETL ni pipelines de validación de datos**.
