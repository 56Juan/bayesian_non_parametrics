# Bayesian Nonparametrics

Este repositorio reúne el estudio y la aplicación de **modelos bayesianos no paramétricos** a datos reales, con foco modular y reproducible en **procesos de Dirichlet y sus extensiones dependientes**. Abarca estimación de densidades con intervalos de credibilidad, regresión con comportamiento heterocedástico y no lineal, clustering y series de tiempo clásicas y funcionales, en **escenarios donde los modelos lineales clásicos resultan insuficientes** y es necesario **capturar heterogeneidad latente y cuantificar explícitamente la incertidumbre de las predicciones**.

---

## 💼 ¿Qué tipo de problemas aborda este repositorio?

Los modelos implementados están pensados para casos como:

- Estimación de densidades con **intervalos de credibilidad**
- Modelos predictivos con **heterogeneidad latente**
- Datos con **colas pesadas, asimetrías o multimodalidad**
- Efectos **no lineales dependientes de covariables**
- Datos de **alta dimensionalidad**
- Evolución temporal de patrones (series de tiempo funcionales)
- Requerimientos de **interpretabilidad** y medición de incertidumbre

---

## 🧩 Estructura del proyecto

La branch `main` funciona como **punto de entrada** al repositorio. Cada branch representa una **línea de modelado independiente**, diseñada para adaptarse a distintos **casos de uso analíticos**.

### 🔹 Branches principales

- **`model_dpm`** *(LISTA)*  
  **Modelos de mezcla basados en procesos de Dirichlet**, orientados a:
  - Estimación de densidades
  - Construcción de **intervalos de credibilidad**

  Implementados mediante **MCMC** y kernels **Normal** y **Laplace**.

- **`model_ddp`** *(EN DESARROLLO)*  
  Modelos avanzados de **procesos de Dirichlet dependientes**, enfocados en:
  - Problemas de **regresión**
  - Obtención de **incertidumbre predictiva**
  - Personalización por covariables
  - Modelos predictivos adaptativos
  - Captura de **heterogeneidad estructural**

  Incluye optimización computacional mediante **Python + C++**.

- **`model_psbp_fd`** *(LISTA)*  
  Implementación de mi tesis **PSBPM-FD**, una extensión del *Probit Stick-Breaking Process* (Chung & Dunson, 2009) a la **predicción de series de tiempo funcionales**. La mezcla depende de covariables mediante un *gating* probit, lo que permite que la ley predictiva cambie de régimen, sea heterocedástica o multimodal, orientada a:
  - **Representación funcional y FPCA** de las curvas, con los scores como objeto de modelado
  - **Evaluación en ventana móvil** con métricas puntuales y distribucionales
  - **Comparación contra referencias**: FAR y Random Forest
  - **Escenarios simulados** (TAR, GARCH, multimodalidad) y **datos reales**

  Implementado con **MCMC en MATLAB** acoplado a un paquete en **Python**.

- **`model_times_series_fd`** *(INACTIVA)*  
  Extensión de los modelos anteriores a **series de tiempo funcionales y multivariadas**, útiles para:
  - Análisis de comportamiento en el tiempo
  - Evolución de riesgo
  - Patrones dinámicos complejos

- **`cookiecutter-setup`** *(SANDBOX)*  
  Estructura reutilizable para levantar rápidamente nuevos proyectos analíticos siguiendo buenas prácticas.

---

## ⚙️ Enfoque técnico (resumido)

- Inferencia completamente bayesiana
- Enfoque **no paramétrico**
- Cuantificación explícita de incertidumbre
- Modelos modulares y extensibles
- Código orientado a reutilización y escalabilidad
- Separación clara entre modelado, simulación y reporting

---

## 🚀 Cómo usar este repositorio

Este repositorio está pensado como:

- Base para **prototipos analíticos avanzados**
- Soporte para **modelos productivos complejos**
- Evidencia de **capacidad técnica en modelado estadístico aplicado**

Cada branch incluye ejemplos, simulaciones y documentación específica para su uso y adaptación.

---

## 📌 Estado del proyecto

Repositorio en desarrollo activo.  
Algunas branches contienen avances incrementales y validaciones en curso.
