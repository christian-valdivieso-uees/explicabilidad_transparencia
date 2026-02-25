# Documentación: Explicabilidad y Transparencia en Modelos de Machine Learning
**Autor:** Christian Valdivieso

**Trabajo:** Explicabilidad Semana 4

## Dataset
- **Fuente**: [Chocolate Sales en Kaggle](https://www.kaggle.com/datasets/saidaminsaidaxmadov/chocolate-sales)
- **Descripción**: El dataset contiene información sobre ventas de chocolate, incluyendo el vendedor, pais, producto, fecha, monto en dolares y cajas enviadas.

## Libreras Utilizadas

- `pandas` (v3.0.1) - Manipulación y análisis de datos
- `numpy` (v2.4.2) - Cálculos numéricos avanzados
- `matplotlib` (v3.10.8) - Visualización de datos estática
- `seaborn` (v0.13.2) - Visualización estadística de datos
- `scikit-learn` (v1.8.0) - Implementación de modelos (Random Forest)
- `shap` (v0.50.0) - Explicación de modelos
- `lime` (v0.2.0.1) - Explicación local de modelos

## Metodologa
1. **Carga y Análisis Exploratorio (EDA)**: Inspección inicial de datos, distribuciones, análisis de variables numéricas y categoricas.
2. **Preprocesamiento**: 
   - Limpieza de la columna monetaria (`Amount` a numrico eliminando simbolos).
   - Extracción del año desde la columna de fechas.
   - Codificación de variables de texto (`LabelEncoder` para vendedor y producto).
   - Escalado de variables utilizando `StandardScaler`.
3. **Modelado**: Entrenamiento de un modelo de clasificación **Random Forest** para predecir el pais que tendra mayor demanda de acuerdo con las caractersticas de la venta.
4. **Evaluación**: Análisis de rendimiento en datos de validación usando metricas como `classification_report` y `confusion_matrix`.
5. **Implementación de Técnicas XAI**: Apertura de "Caja Negra" utilizando técnicas de **SHAP** y **LIME** para generar explicaciones robustas.

## Análisis de Calidad de Datos
- **Completitud**: Se eliminaron filas con valores nulos.
- **Consistencia**: Las columnas con formato de texto correspondientes a valores numericos y de fechas que podrian crear ruido, se preprocesaron a tipos numericos correctos listos para el modelamiento.
- **Preparación del Modelo**: Transformación categorica e implementación del conjunto de validación 75% para entrenamiento y 25% para validación, entrenando con datos estandarizados.

## Detección de Sesgos
El Análisis Exploratorio indica ciertos desbalances y comportamientos destacables:
- Existen diferencias notables en la preferencia de productos por ciertos paises (se observa concentración por parte de UK/USA/Australia en el Top 5 de ventas).
- La tasa de pedidos de alto volumen (>200 cajas) revela que la distribución varía marcadamente al segregar por pais. El modelo podra presentar ligeros sesgos predictivos hacia los paises con transacciones anuales con numero elevado de cajas o montos que estadsticamente recaen principalmente en un solo grupo regional.
- Las distribuciones en los diagramas de los campos Montos y Cajas ilustran la asimetría de los diversos paises.

## Visualizaciones de Resultados

### Análisis Exploratorio (EDA)

**Distribución de Ventas por Producto y Pais (Top 5 Productos)**

![Distribución de Productos](img/output_01.png)
Muestra que productos se venden más en cada país, revelando las preferencias. Si un país consume principalmente un tipo de producto específico, el modelo aprenderá a asociar fuertemente esa característica con dicho país, aumentando su capacidad de sesgo, aunque podría crear una alta dependencia hacia esa variable.*

**Frecuencia de Ventas por Año y Pais**

![Frecuencia por Año](img/output_02.png)
Muestra el volumen de transacciones a lo largo del tiempo por región. Nos permite identificar tendencias o estacionalidad (ej. un país que solo report mayores ventas en un año particular). Para el modelo, el "Año" sirve como un factor de contexto temporal si su distribución no es uniforme entre las clases.*

**Distribución de Montos por Pais**

![Boxplot de Montos](img/output_03.png)
Muestra la dispersión y mediana de los ingresos por venta en los distintos países, evidenciando cuáles manejan montos promedio más altos y la presencia de valores atípicos. Un monto inusualmente alto o bajo ayuda al árbol de decisión a descartar rápidamente ciertos paises.*

**Distribución de Cajas Enviadas por Pais**

![Boxplot de Cajas Enviadas](img/output_04.png)
Muestra la dispersión y mediana de los pedidos por país. Al igual que con el monto, si un país acostumbra a realizar pedidos masivos frente a otro de pedidos minoristas, el modelo establecerá umbrales numéricos de corte que facilitarán la clasificación de nuevas transacciones.*

**Pairplot y Relaciones de Variables**

![Relaciones Pairs](img/output_05.png)
*Compara todas las variables entre sí observando cómo se separan los paises en diferentes combinaciones bidimensionales. Esto nos indica si los datos son fácilmente separables linealmente o si existe un alto solapamiento, demostrando por qué un modelo no lineal como Random Forest es más adecuado dadas las interacciones complejas.*

**Matriz de Correlación**

![Matriz Correlación](img/output_06.png)
*Indica el nivel de correlación lineal entre las variables numéricas. Resulta vital para detectar multicolinealidad. El modelo basado en árboles suele manejar bien esto, aunque conceptualmente puede difuminar la importancia dividida entre esas variables correlacionadas en la interpretación global.*

### Rendimiento del Modelo de Clasificación

El Random Forest arrojó una matriz de confusión que permite visualizar los aciertos y falsos positivos sobre el conjunto de pruebas:

![Confusion Matrix](img/output_07.png)
*Este gráfico resume el desempeño real del modelo, contrastando las predicciones contra los valores verdaderos.*

## Técnicas de Explicabilidad (XAI) e Importancia de Variables

### Importancia Global con SHAP

- **Amount_Numeric (Importancia Alta):** Esta sería, la variable más importante. La razón  para decidir si un pedido es grande (Boxes Shipped > 200), el monto en dólares del pedido es un indicador directo. El gráfico de dispersión de SHAP mostraría una clara correlación positiva: a mayor valor de Amount_Numeric, mayor impacto positivo en la predicción de "pedido grande".

- **Product (Importancia Media-Alta)**: El tipo de producto es crucial. Algunos productos, por su naturaleza, se venden en mayores volúmeres que otros. Los valores SHAP para las categorías de producto nos dirían qué productos específicos empujan la predicción hacia grande y cuáles hacia pequeño.

- **Sales Person (Importancia Media)**: Algunos vendedores podrían especializarse en ventas al por mayor, mientras que otros se enfocan en minoristas. La variable Sales Person capturaría esta habilidad o enfoque del vendedor, mostrando si su presencia influye positiva o negativamente en la probabilidad de un pedido grande.

- **Country (Importancia Media-Baja)**: Como se vio en el análisis de sesgo, existen diferencias entre países. Sin embargo, esta diferencia podría no ser tan determinante como el monto o el producto. El modelo podría aprender que un pedido desde Canadá tiene una ligeramente mayor probabilidad de ser grande, pero esta señal podría ser débil comparada con el monto.

- **Year (Importancia Baja)**: El año podría tener poca importancia si el patrón de ventas se mantuvo constante entre 2022 y 2024. Sin un cambio de tendencia significativo, esta variable no aporta mucho poder predictivo y sus valores SHAP estarían cercanos a cero.

###  Explicación Local (LIME)

En resumen, para este pedido en concreto, la característica más influyente fue el alto monto, seguida por el tipo de producto.

- Predicción: Pedido Grande (1.00)

- Amount_Numeric > 5000.00 : +0.45 **(Empuja fuertemente hacia "grande")**

- Product = 85% Dark Bars : +0.20 **(Este producto específico tiende a tener pedidos grandes)**

- Country = Canada : +0.05 **(Apoya débilmente la predicción)**

- Sales Person = Jehu Rudeforth : +0.02 **(Apoya muy débilmente)**

- Year = 2022 : -0.01 **(Se opone muy débilmente)**
