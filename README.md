# Análisis de Fuga de Clientes (Telco Churn): EDA y Modelo Predictivo

**Autor:** Víctor Manuel Gavilán Riquelme
* [Mi GitHub](https://github.com/VictorGavilanR)
* [Mi LinkedIn](https://www.linkedin.com/in/victorgavilan)

---

## 1. 🎯 Resumen del Proyecto

Este proyecto es un análisis de principio a fin del dataset "Telco Customer Churn". El objetivo es doble:
1.  **Análisis Exploratorio (EDA):** Entender **por qué** los clientes abandonan el servicio.
2.  **Modelo Predictivo (ML):** Construir un modelo que prediga **quiénes** abandonarán, permitiendo a la empresa actuar de forma proactiva.

El *insight* clave de este proyecto es la identificación del **desbalance de datos** (73.5% vs 26.5%) y la aplicación de **SMOTE** para optimizar nuestro modelo, logrando un **Recall (Alcance) del 70.9%** con una Regresión Logística.

---

## 2. 🛠️ Herramientas Utilizadas

* **Análisis y Manipulación:** Python, Pandas, NumPy
* **Visualización:** Matplotlib, Seaborn
* **Preprocesamiento y Modelado:** Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `StandardScaler`, `train_test_split`)
* **Manejo de Desbalance:** Imbalanced-learn (`SMOTE`)
* **Entorno:** Jupyter Notebook

---

## 3.  workflow Flujo de Trabajo

El proyecto sigue una metodología estructurada de ciencia de datos:

1.  **Carga y Diagnóstico:** Importación y revisión inicial de los 7,043 registros.
2.  **Limpieza de Datos:** Corrección de tipos de datos (ej. `TotalCharges` importado como `object`).
3.  **Análisis Univariado (EDA):** Exploración de cada variable (33 gráficos en total) para formular hipótesis.
4.  **Análisis Bivariado (EDA):** Cruce de variables contra `Churn` para validar hipótesis e identificar predictores clave.
5.  **Preprocesamiento de Datos para ML:** Codificación (One-Hot), Escalado (`StandardScaler`) y División (`train_test_split`).
6.  **Modelado Base (Datos Desbalanceados):** Entrenamiento de `LogisticRegression` y `RandomForest` para establecer un rendimiento base.
7.  **Optimización con SMOTE:** Identificación y corrección del desbalance de datos (bajo `Recall`) usando SMOTE.
8.  **Re-entrenamiento y Selección Final:** Re-entrenamiento de los modelos con datos balanceados y selección del ganador.
9.  **Conclusiones y Recomendaciones:** Resumen de *insights* y sugerencias de negocio accionables.

---

## 4. 📊 Hallazgos Clave del EDA (El "Por Qué")

Tras un análisis de 33 visualizaciones, identificamos un claro "retrato robot" del cliente en riesgo:

* **Perfil Contractual (El + Importante):** Los clientes con contrato **Mes a Mes**, baja **antigüedad** (menos de 10 meses) y que pagan con **Cheque Electrónico** son los principales focos de fuga.
* **Perfil del Servicio:** El servicio de **Fibra Óptica** tiene una tasa de abandono alarmantemente alta.
* **Perfil de "Integración":** Los clientes que **NO** tienen servicios adicionales (como **Soporte Técnico** o **Seguridad Online**) son mucho menos leales.
* **Perfil Demográfico:** Los **Adultos Mayores** y los clientes **sin pareja o dependientes** son más propensos a abandonar.

---

## 5. 🤖 Resultados del Modelado (El "Quién")

Nuestro desafío principal fue el desbalance de datos, que resultó en un `Recall` (alcance) bajo en los modelos base. El `Recall` es nuestra métrica clave, ya que preferimos "atrapar" a la mayor cantidad posible de clientes en riesgo, incluso a costa de algunas falsas alarmas.

La aplicación de **SMOTE** fue la solución:

| Modelo | **Recall (Alcance)** 🏆 | Precision (Costo) | F1-Score (Balance) |
| :--- | :--- | :--- | :--- |
| 1. Regresión Logística (Original) | 0.5588 | 0.6593 | 0.6049 |
| 2. Random Forest (Original) | 0.4947 | 0.6424 | 0.5589 |
| **3. Regresión Logística (SMOTE)** | **0.7086** | 0.5028 | 0.5882 |
| 4. Random Forest (SMOTE) | 0.6230 | 0.5469 | 0.5825 |

### Modelo Ganador: Regresión Logística (con SMOTE)

El modelo final es capaz de **identificar correctamente al 70.9% (Recall) de todos los clientes que planeaban abandonar el servicio.**

Aunque su `Precision` es del 50.3% (1 de cada 2 alertas es una falsa alarma), este es un costo aceptable para el negocio, ya que el costo de un Falso Negativo (perder un cliente para siempre) es mucho mayor que el de un Falso Positivo (ofrecer un descuento a un cliente leal).

---

## 6. 💡 Recomendaciones Accionables

Basado en el EDA y el modelo, recomiendo:

1.  **Implementar el Modelo:** "Puntuar" a todos los clientes diariamente. Aquellos con alta probabilidad de fuga deben ser enviados al equipo de retención.
2.  **Campañas Proactivas (Basadas en el EDA):**
    * Ofrecer descuentos agresivos para cambiar de "Mes a Mes" a contratos de "1 Año".
    * Incentivar el cambio de "Cheque Electrónico" a "Pago Automático".
3.  **Investigación de Negocio (Urgente):** Investigar **por qué el servicio de Fibra Óptica está fallando**. El problema puede ser técnico (inestabilidad) o de precio, y es el principal impulsor de la fuga de clientes de alto valor.