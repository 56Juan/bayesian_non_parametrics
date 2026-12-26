# Bayesian Nonparametrics

Este repositorio reúne el estudio y la aplicación de **modelos bayesianos no paramétricos** y de **series de tiempo funcionales**, con datos simulados y reales. La línea bayesiana se centra en los **procesos de Dirichlet y sus extensiones dependientes**, y abarca la estimación de densidades, la regresión y la predicción de curvas. La complementa una línea de **modelos clásicos** para series de tiempo funcionales.

> [!IMPORTANT]
> **La branch `main` es el punto de entrada al repositorio y no contiene código.**  
> Cada branch es una **línea de modelado independiente**, con su propio paquete, notebooks y documentación.

---

## 🧩 Contenido del repositorio

| Branch | Contenido | Datos | Estado |
|---|---|---|---|
| [`model_dpm`](https://github.com/56Juan/bayesian_non_parametrics/tree/model_dpm) | Mezclas de procesos de Dirichlet | Simulados y salarios de empleados | Lista |
| [`model_ddp`](https://github.com/56Juan/bayesian_non_parametrics/tree/model_ddp) | Procesos de Dirichlet dependientes | Simulados y resistencia del concreto | En desarrollo |
| [`model_psbp_fd`](https://github.com/56Juan/bayesian_non_parametrics/tree/model_psbp_fd) | Mezcla probit stick-breaking para curvas (tesis) | Simulados y reales | Lista |
| [`model_times_series_fd`](https://github.com/56Juan/bayesian_non_parametrics/tree/model_times_series_fd) | Modelos clásicos de series funcionales | Demanda eléctrica, BTC y PM2.5 | En desarrollo |
| [`cookiecutter-setup`](https://github.com/56Juan/bayesian_non_parametrics/tree/cookiecutter-setup) | Estructura de carpetas y ambientes | No aplica | Sandbox |

---

## 📐 Modelos

### `model_dpm`: mezclas de procesos de Dirichlet

Modelo de mezcla con kernels **Normal** y **Laplace** e hiperparámetros aleatorios, estimado mediante **slice sampling** (Walker, 2007).

**Qué permite:**
- Estimar una densidad sin fijar de antemano el número de grupos
- Construir **intervalos de credibilidad** para esa densidad
- Representar datos **asimétricos o multimodales**

### `model_ddp`: procesos de Dirichlet dependientes

Modelos de regresión en que la mezcla depende de las covariables, por los pesos o por los átomos: **LSBP** (logit stick-breaking), **PSBP** (probit stick-breaking) y **DDP lineal**. Implementados en **Python + C++**.

**Qué permite:**
- Capturar efectos **no lineales** de las covariables
- Modelar una **varianza que cambia** con las covariables
- Obtener la **incertidumbre** de cada predicción

### `model_psbp_fd`: predicción de series de tiempo funcionales

Implementación de mi tesis, **PSBPM-FD**, una extensión del *Probit Stick-Breaking Process* (Chung & Dunson, 2009) al caso en que cada observación es una curva. Las curvas se representan por sus componentes principales funcionales (FPCA), y los pesos de la mezcla dependen de las curvas anteriores. El **MCMC** se ejecuta en **MATLAB** y el resto en **Python**.

**Qué permite:**
- Predecir curvas completas con sus **bandas de predicción**
- Que la predicción **cambie de régimen**, de varianza o tenga varias modas según el estado del proceso
- Comparar su desempeño contra **FAR** y **Random Forest**

### `model_times_series_fd`: modelos clásicos de series funcionales

Modelos **no bayesianos** para pronosticar curvas diarias: autorregresivo funcional (**FAR**), su versión con variables exógenas (**FARX**) y **SARIMA funcional**, con la persistencia como referencia.

**Qué permite:**
- Pronosticar las curvas de los días siguientes
- Comparar modelos sobre las **mismas series, partición y métricas**
- Estudiar cómo influye la **base** con que se representan las curvas

### `cookiecutter-setup`: estructura de trabajo

Configuración de carpetas y ambientes mediante Cookiecutter.

**Qué permite:**
- Iniciar nuevas líneas de trabajo con una **estructura común**

---

## ⚙️ Cómo usar este repositorio

Cada branch se usa por separado. Su README describe el modelo, la estructura de carpetas y los datos.

```bash
git clone https://github.com/56Juan/bayesian_non_parametrics.git
cd bayesian_non_parametrics
git checkout model_dpm
```

---

## 🎯 Foco del repositorio

Este repositorio fue construido con dos objetivos:

1. **Bases de mi tesis.** Las branches recorren el camino hacia el modelo de `model_psbp_fd`: `model_dpm` parte de la estimación de densidades, `model_ddp` incorpora la dependencia de covariables y `model_times_series_fd` estudia los modelos clásicos para el mismo tipo de datos.
2. **Ofrecer un trabajo modular y aplicable en otros contextos.** Cada branch separa los modelos, los datos, los gráficos y los resultados, de modo que sus componentes puedan reutilizarse con otros datos y en problemas distintos a los de la tesis.
