# Guía Completa del Proceso de Machine Learning Supervisado

## Índice
1. [Introducción](#introducción)
2. [Conceptos Fundamentales](#conceptos-fundamentales)
3. [Proceso Paso a Paso](#proceso-paso-a-paso)
4. [Evaluación del Modelo](#evaluación-del-modelo)
5. [Problemas Comunes](#problemas-comunes)
6. [Código de Referencia](#código-de-referencia)

---

## Introducción

**Machine Learning (ML)** es el proceso mediante el cual una computadora aprende patrones a partir de datos para hacer predicciones o tomar decisiones sin ser programada explícitamente.

### Tipos de Machine Learning

- **Aprendizaje Supervisado**: El modelo aprende de datos etiquetados (con respuestas conocidas)
- **Aprendizaje No Supervisado**: El modelo encuentra patrones en datos sin etiquetas
- **Aprendizaje por Refuerzo**: El modelo aprende mediante recompensas y castigos

Esta guía se enfoca en **Aprendizaje Supervisado**.

---

## Conceptos Fundamentales

### Aprendizaje Supervisado

En el aprendizaje supervisado, trabajamos con:

- **Características (Features/X)**: Variables de entrada que el modelo usa para hacer predicciones
- **Etiqueta (Label/Target/y)**: Variable que queremos predecir

### Tipos de problemas supervisados

#### 1. Regresión
Predecir un **valor numérico continuo**.

**Ejemplos:**
- Predecir el precio de una casa
- Estimar la temperatura
- Calcular ventas futuras

**Modelos comunes:**
- Regresión Lineal
- Regresión Polinomial
- Random Forest Regressor

#### 2. Clasificación
Predecir una **categoría o clase**.

**Ejemplos:**
- Determinar si un email es spam o no
- Clasificar imágenes de animales
- Diagnosticar enfermedades

**Modelos comunes:**
- Regresión Logística
- K-Nearest Neighbors (KNN)
- Support Vector Machines (SVM)
- Árboles de Decisión

---

## Proceso Paso a Paso

### 1. Obtención de Datos

El primer paso es cargar tus datos en un formato manejable, típicamente con Pandas.

```python
import pandas as pd

# Cargar datos desde un CSV
df = pd.read_csv('datos.csv')

# Ver las primeras filas
df.head()
```

---

### 2. Análisis Exploratorio de Datos (EDA)

El EDA te ayuda a entender tus datos antes de entrenar un modelo.

#### a) Explorar la estructura

```python
# Ver información general
df.info()

# Estadísticas descriptivas
df.describe()

# Ver tipos de datos
df.dtypes

# Ver dimensiones
df.shape
```

#### b) Visualizar los datos

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Histogramas
df.hist(figsize=(12, 8))
plt.show()

# Gráficos de dispersión
sns.scatterplot(data=df, x='feature1', y='target')
plt.show()

# Boxplots para detectar outliers
sns.boxplot(data=df)
plt.show()
```

#### c) Identificar valores nulos

```python
# Contar valores nulos
df.isnull().sum()

# Visualizar valores nulos
sns.heatmap(df.isnull(), cbar=False)
plt.show()
```

---

### 3. Limpieza y Preprocesamiento de Datos

#### a) Manejo de valores nulos

**Opción 1: Eliminar filas con valores nulos**
```python
df = df.dropna()
```

**Opción 2: Rellenar con un valor**
```python
# Rellenar con la media
df['columna'] = df['columna'].fillna(df['columna'].mean())

# Rellenar con la mediana
df['columna'] = df['columna'].fillna(df['columna'].median())

# Rellenar con un valor específico
df['columna'] = df['columna'].fillna(0)
```

#### b) Manejo de outliers (valores atípicos)

Los outliers son valores extremos que pueden afectar el modelo.

```python
# Identificar outliers con IQR
Q1 = df['columna'].quantile(0.25)
Q3 = df['columna'].quantile(0.75)
IQR = Q3 - Q1

# Filtrar outliers
df = df[(df['columna'] >= Q1 - 1.5*IQR) & (df['columna'] <= Q3 + 1.5*IQR)]
```

#### c) Convertir variables categóricas a numéricas

La mayoría de modelos de ML requieren datos numéricos. Si tienes columnas con categorías (texto), debes convertirlas.

**Usando get_dummies (One-Hot Encoding):**

```python
# Ejemplo: columna 'Color' con valores [Rojo, Verde, Azul]
df = pd.get_dummies(df, columns=['Color'], dtype=int)

# Resultado: crea 3 nuevas columnas (Color_Rojo, Color_Verde, Color_Azul)
# con valores 0 o 1 indicando si la fila tiene ese color
```

**Después de crear las columnas dummy, elimina la columna original categórica** (esto lo hace automáticamente `get_dummies`).

#### d) Crear o eliminar columnas

```python
# Crear nueva columna
df['nueva_feature'] = df['feature1'] * df['feature2']

# Eliminar columna
df = df.drop('columna_innecesaria', axis=1)
```

---

### 4. Análisis de Correlación

La correlación mide la relación entre variables. Es importante para:
- Identificar features importantes para predecir la etiqueta
- Detectar multicolinealidad (features muy correlacionadas entre sí)

```python
# Calcular matriz de correlación
correlacion = df.corr()

# Visualizar con heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlacion, annot=True, cmap='coolwarm', center=0)
plt.show()
```

#### ¿Qué buscar?

**✅ Bueno:**
- Features con **alta correlación con la etiqueta** (ej: 0.7, 0.8)
- Features con **baja correlación entre sí** (ej: 0.1, 0.3)

**❌ Problema - Multicolinealidad:**
- Dos features con **correlación muy alta entre sí** (ej: 0.95, 1.0)
- Esto indica información redundante
- **Solución:** Eliminar una de las features correlacionadas

**Ejemplo:**
```python
# Si "Area_m2" y "Area_pies2" tienen correlación de 1.0
# Elimina una de ellas
df = df.drop('Area_pies2', axis=1)
```

---

### 5. Separar Características y Etiqueta

Antes de entrenar, define qué quieres predecir (etiqueta) y qué datos usarás para predecir (características).

```python
# X: características (todas las columnas excepto la etiqueta)
X = df.drop('etiqueta', axis=1)

# y: etiqueta (lo que queremos predecir)
y = df['etiqueta']
```

---

### 6. División en Datos de Entrenamiento y Prueba

Dividir los datos permite entrenar el modelo con una parte y evaluarlo con otra (datos "nuevos" que el modelo no ha visto).

```python
from sklearn.model_selection import train_test_split

# Dividir: 80% entrenamiento, 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,  # 20% para prueba
    random_state=42  # Para reproducibilidad
)
```

**Proporciones comunes:**
- 80/20 (80% train, 20% test)
- 70/30 (70% train, 30% test)

---

### 7. Escalamiento de Datos (Opcional pero Importante)

El escalamiento normaliza las características para que estén en la misma escala.

#### ¿Cuándo es necesario?

**SÍ necesitas scaling para:**
- Regresión Logística
- Support Vector Machines (SVM)
- K-Nearest Neighbors (KNN)
- Redes Neuronales
- Regresión Lineal (menos crítico pero recomendado)

**NO necesitas scaling para:**
- Árboles de Decisión
- Random Forest
- XGBoost

#### ¿Por qué?

Cuando las features tienen escalas muy diferentes (ej: edad 0-100 vs población 0-50000), los modelos basados en distancias o magnitudes pueden dar más importancia a los números grandes.

#### Cómo aplicar scaling

```python
from sklearn.preprocessing import StandardScaler

# Crear el scaler
scaler = StandardScaler()

# Entrenar el scaler con datos de entrenamiento y transformar
X_train_escalado = scaler.fit_transform(X_train)

# Solo transformar datos de prueba (usar lo aprendido de train)
X_test_escalado = scaler.transform(X_test)
```

**⚠️ IMPORTANTE:**
- En train: `fit_transform()` (calcula media/desviación Y transforma)
- En test: `transform()` (solo transforma usando los valores de train)

**Nunca uses `fit_transform()` en test**, porque el scaler debe usar las mismas estadísticas que aprendió del conjunto de entrenamiento.

---

### 8. Selección y Entrenamiento del Modelo

Elige el modelo apropiado para tu tipo de problema.

#### Para Regresión (predecir números)

```python
from sklearn.linear_model import LinearRegression

# Crear el modelo
modelo = LinearRegression()

# Entrenar el modelo
modelo.fit(X_train_escalado, y_train)
```

#### Para Clasificación (predecir categorías)

```python
from sklearn.linear_model import LogisticRegression

# Crear el modelo
modelo = LogisticRegression()

# Entrenar el modelo
modelo.fit(X_train_escalado, y_train)
```

**El proceso es el mismo, solo cambia el modelo importado.**

---

### 9. Hacer Predicciones

Una vez entrenado, el modelo puede hacer predicciones con datos nuevos.

```python
# Predecir con datos de prueba
predicciones = modelo.predict(X_test_escalado)

# Ver las primeras predicciones
print(predicciones[:5])
```

---

### 10. Comparar Predicciones vs Valores Reales

Para ver qué tan bien funcionó el modelo, compara las predicciones con los valores reales.

```python
# Crear un DataFrame para comparar
comparacion = pd.DataFrame({
    'Real': y_test,
    'Predicción': predicciones
})

print(comparacion.head(10))
```

---

## Evaluación del Modelo

### 1. Score del Modelo

El score mide qué tan bien el modelo se ajusta a los datos.

```python
# Score en datos de entrenamiento
score_train = modelo.score(X_train_escalado, y_train)
print(f"Score Train: {score_train:.3f}")

# Score en datos de prueba
score_test = modelo.score(X_test_escalado, y_test)
print(f"Score Test: {score_test:.3f}")
```

**Interpretación:**
- Valores entre 0 y 1
- Más cercano a 1 = mejor
- Para regresión: R² (proporción de varianza explicada)
- Para clasificación: Accuracy (porcentaje de aciertos)

---

### 2. Detección de Overfitting y Underfitting

Comparar los scores de train y test es crucial para diagnosticar problemas.

#### ✅ Buen Ajuste (Goal)
```
Train Score: 0.85
Test Score:  0.82
```
- Ambos scores altos
- Diferencia pequeña (≈3-5%)
- El modelo generaliza bien

#### ❌ Overfitting (Sobreajuste)
```
Train Score: 0.98
Test Score:  0.65
```
- Train score muy alto
- Test score mucho más bajo
- Diferencia grande (>10-15%)
- El modelo "memorizó" los datos de entrenamiento

**Causas:**
- Modelo muy complejo
- Poco datos de entrenamiento
- Entrenamiento excesivo

**Soluciones:**
- Conseguir más datos
- Simplificar el modelo
- Usar regularización
- Aplicar validación cruzada

#### ❌ Underfitting (Subajuste)
```
Train Score: 0.55
Test Score:  0.53
```
- Ambos scores bajos
- El modelo es demasiado simple

**Soluciones:**
- Usar un modelo más complejo
- Agregar más features
- Entrenar por más tiempo
- Feature engineering

---

### 3. Métricas Adicionales

Dependiendo del tipo de problema, hay métricas específicas:

#### Para Regresión

**Mean Squared Error (MSE):**
```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test, predicciones)
print(f"MSE: {mse}")
```

**Root Mean Squared Error (RMSE):**
```python
import numpy as np

rmse = np.sqrt(mse)
print(f"RMSE: {rmse}")
```

RMSE está en las mismas unidades que tu variable objetivo, es más fácil de interpretar.

**Mean Absolute Error (MAE):**
```python
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test, predicciones)
print(f"MAE: {mae}")
```

#### Para Clasificación

```python
from sklearn.metrics import classification_report, confusion_matrix

# Reporte completo
print(classification_report(y_test, predicciones))

# Matriz de confusión
print(confusion_matrix(y_test, predicciones))
```

---

## Problemas Comunes

### 1. Overfitting

**Síntomas:**
- Score de train muy alto (>0.95)
- Score de test mucho más bajo
- Gran diferencia entre ambos (>15%)

**Soluciones:**
- Conseguir más datos de entrenamiento
- Reducir la complejidad del modelo
- Usar regularización (L1, L2, dropout)
- Aplicar validación cruzada
- Early stopping en modelos iterativos

### 2. Underfitting

**Síntomas:**
- Score de train bajo (<0.70)
- Score de test también bajo
- Diferencia pequeña entre ambos

**Soluciones:**
- Usar un modelo más complejo
- Agregar más características
- Crear nuevas features (feature engineering)
- Entrenar por más epochs/iteraciones
- Ajustar hiperparámetros

### 3. Multicolinealidad

**Síntomas:**
- Features con correlación >0.9 entre sí
- Modelo inestable
- Coeficientes extraños

**Solución:**
- Eliminar una de las features correlacionadas
- Usar PCA (reducción de dimensionalidad)

### 4. Datos Desbalanceados (Clasificación)

**Síntoma:**
- Una clase tiene muchas más muestras que otra
- Alta accuracy pero malas predicciones en la clase minoritaria

**Soluciones:**
- Rebalancear las clases (oversampling/undersampling)
- Usar métricas como F1-score en lugar de accuracy
- Ajustar pesos de clases en el modelo

---

## Código de Referencia

### Flujo Completo - Regresión

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Cargar datos
df = pd.read_csv('datos.csv')

# 2. EDA básico
print(df.info())
print(df.describe())
print(df.isnull().sum())

# 3. Visualizar correlaciones
sns.heatmap(df.corr(), annot=True)
plt.show()

# 4. Limpieza
df = df.dropna()  # Eliminar nulos

# 5. Convertir categóricas a numéricas
df = pd.get_dummies(df, columns=['columna_categorica'], dtype=int)

# 6. Separar X e y
X = df.drop('etiqueta', axis=1)
y = df['etiqueta']

# 7. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Scaling
scaler = StandardScaler()
X_train_esc = scaler.fit_transform(X_train)
X_test_esc = scaler.transform(X_test)

# 9. Entrenar modelo
modelo = LinearRegression()
modelo.fit(X_train_esc, y_train)

# 10. Predicciones
predicciones = modelo.predict(X_test_esc)

# 11. Evaluación
print(f"Train Score: {modelo.score(X_train_esc, y_train):.3f}")
print(f"Test Score: {modelo.score(X_test_esc, y_test):.3f}")

# 12. Métricas adicionales
mse = mean_squared_error(y_test, predicciones)
rmse = np.sqrt(mse)
print(f"RMSE: {rmse:.2f}")

# 13. Comparación
comparacion = pd.DataFrame({
    'Real': y_test,
    'Predicción': predicciones
})
print(comparacion.head())
```

### Flujo Completo - Clasificación

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# 1-7. Igual que en regresión (hasta train/test split)

# 8. Scaling
scaler = StandardScaler()
X_train_esc = scaler.fit_transform(X_train)
X_test_esc = scaler.transform(X_test)

# 9. Entrenar modelo
modelo = LogisticRegression()
modelo.fit(X_train_esc, y_train)

# 10. Predicciones
predicciones = modelo.predict(X_test_esc)

# 11. Evaluación
print(f"Train Score: {modelo.score(X_train_esc, y_train):.3f}")
print(f"Test Score: {modelo.score(X_test_esc, y_test):.3f}")

# 12. Métricas de clasificación
print("\nClassification Report:")
print(classification_report(y_test, predicciones))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predicciones))
```

---

## Resumen del Proceso

1. **Obtener datos** → `pd.read_csv()`
2. **EDA** → `.info()`, `.describe()`, visualizaciones
3. **Limpieza** → nulos, outliers, duplicados
4. **Preprocesamiento** → `get_dummies()` para categóricas
5. **Análisis de correlación** → `.corr()`, eliminar multicolinealidad
6. **Separar X e y** → features vs etiqueta
7. **Train/test split** → `train_test_split()`
8. **Scaling** (si es necesario) → `StandardScaler()`
9. **Entrenar modelo** → `modelo.fit()`
10. **Predecir** → `modelo.predict()`
11. **Evaluar** → `.score()`, detectar overfitting
12. **Métricas adicionales** → MSE, RMSE, classification_report

---

## Próximos Pasos

Una vez domines este proceso básico, puedes explorar:

- **Validación cruzada** (cross-validation)
- **Ajuste de hiperparámetros** (GridSearchCV)
- **Ensambles** (Random Forest, XGBoost)
- **Reducción de dimensionalidad** (PCA)
- **Feature engineering** avanzado
- **Pipelines** de sklearn
- **Deep Learning** con TensorFlow/PyTorch

---

**¡Felicidades!** Ahora tienes una guía completa del proceso de Machine Learning supervisado. Practica con diferentes datasets y experimenta con distintos modelos.
