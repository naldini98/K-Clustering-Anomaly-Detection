# Proyecto 3: Segmentación de Pacientes y Detección de Anomalías

Proyecto de Machine Learning para aplicar técnicas de clustering (K-Means) y detección de anomalías usando distribución gaussiana y PCA.

---

## Descripción

Este proyecto implementa algoritmos de **aprendizaje no supervisado** para:

1. **Segmentar pacientes en grupos** (clustering con K-Means)
2. **Detectar casos anómalos** (modelo gaussiano)
3. **Reducir dimensionalidad** (PCA)

**Dataset**: Heart Failure Clinical Records (u otro dataset médico)

---

## Conceptos del Curso Aplicados

**K-Means Clustering**
- Algoritmo de clustering iterativo
- Asignación de puntos a centroides
- Actualización de centroides

**Método del Codo (Elbow Method)**
- Selección del número óptimo de clusters (K)
- Gráfico de inercia vs K
- Identificación del "codo"

**PCA (Principal Component Analysis)**
- Reducción dimensional
- Componentes principales
- Varianza explicada

**Detección de Anomalías con Distribución Gaussiana**
- Modelo gaussiano multivariado
- Cálculo de p(x) para cada ejemplo
- Threshold epsilon (ε) para clasificar anomalías

---

## Estructura del Proyecto

```
02_segmentacion_anomalias/
│
├── data/
│   ├── raw/
│   │   └── heart_failure_clinical_records_dataset.csv  # Dataset original
│   └── processed/
│       ├── data_clean.csv                 # Sin valores faltantes
│       └── data_normalized.csv            # Normalizado (media=0, std=1)
│
├── scripts/
│   ├── config.py                          # Configuración (rutas, hiperparámetros)
│   ├── utils.py                           # Funciones auxiliares
│   ├── 01_eda_preprocessing.py            # Exploración + Limpieza + Normalización
│   ├── 02_clustering_kmeans.py            # K-Means + Método Codo + Análisis Clusters
│   └── 03_pca_anomalies.py                # Detección Anomalías Gaussiana (2 features)
│
├── models/
│   ├── scaler.pkl                         # StandardScaler entrenado
│   ├── kmeans_model.pkl                   # K-Means entrenado
│   └── pca_model.pkl                      # PCA entrenado
│
├── results/
│   ├── correlacion_features.png           # Heatmap de correlaciones
│   ├── elbow_method.png                   # Método del codo (elegir K)
│   ├── clusters_visualization_2d.png      # Clusters en 2D con PCA
│   ├── cluster_profiles.csv               # Características promedio por cluster
│   ├── pca_variance_explained.png         # Varianza explicada por componentes
│   └── anomalies_detected.png             # Anomalías detectadas (modelo gaussiano)
│
├── README.md                              # Este archivo
├── requirements.txt                       # Dependencias de Python
└── .gitignore                             # Archivos a ignorar en Git
```

---

## Instalación y Configuración

### 1. Clonar el repositorio (o descargar el proyecto)

```bash
cd 02_segmentacion_anomalias
```

### 2. Crear un entorno virtual (recomendado)

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Descargar el dataset

- Descarga el dataset `heart_failure_clinical_records_dataset.csv` de [UCI ML Repository](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)
- Colócalo en `data/raw/heart_failure_clinical_records_dataset.csv`

**Nota:** El dataset ya viene incluido en este repositorio para facilitar la ejecución.

---

## Uso del Proyecto

### Pipeline Completo

Ejecutar los scripts en orden:

```bash
# 1. Preprocesamiento
cd scripts
python 01_eda_preprocessing.py

# 2. Clustering
python 02_clustering_kmeans.py

# 3. Detección de Anomalías Gaussiana
python 03_pca_anomalies.py
```

### Paso a Paso

#### **Script 1: EDA y Preprocesamiento**

```bash
python scripts/01_eda_preprocessing.py
```

**Implementa:**
1. Carga de datos
2. Análisis exploratorio (estadísticas, histogramas, correlaciones)
3. Limpieza (valores faltantes, duplicados)
4. Normalización con `StandardScaler`
5. Guardado de datos procesados

**Genera:**
- `data/processed/data_clean.csv`
- `data/processed/data_normalized.csv`
- `models/scaler.pkl`
- `results/correlacion_features.png`

---

#### **Script 2: Clustering con K-Means**

```bash
python scripts/02_clustering_kmeans.py
```

**Implementa:**
1. Método del Codo (probar K de 2 a 10)
2. Entrenamiento de K-Means con K óptimo
3. Visualización de clusters en 2D (usando PCA)
4. Análisis de perfiles de clusters

**Genera:**
- `models/kmeans_model.pkl`
- `results/elbow_method.png`
- `results/clusters_visualization_2d.png`
- `results/cluster_profiles.csv`

**IMPORTANTE:** Después de ver el gráfico del codo, actualiza `config.OPTIMAL_K` con el valor que elijas.

---

#### **Script 3: Detección de Anomalías Gaussiana**

```bash
python scripts/03_pca_anomalies.py
```

**Implementa:**
1. Selección de 2 features más gaussianas (normaltest) o manual
2. Transformación Yeo-Johnson opcional para aproximar gausianidad
3. Detección de anomalías con modelo gaussiano bivariado:
   - Calcular μ y σ² de cada feature
   - Calcular p(x) = p(x₁) · p(x₂) usando densidad gaussiana
   - Clasificar como anomalía si p(x) < percentil configurado o ε
4. Visualización en 2D con ejes de las features seleccionadas

**Fórmula aplicada:**
```
p(xⱼ; μⱼ, σⱼ²) = (1/√(2πσⱼ²)) · exp(-(xⱼ - μⱼ)²/(2σⱼ²))
P(x) = p(x₁) · p(x₂)
```

**Genera:**
- `results/anomalies_detected.png` (visualización en 2D)

---

## Resultados Esperados

### 1. Clustering
- **Método del Codo**: Gráfico que muestra el K óptimo
- **Clusters**: Grupos de pacientes con características similares
- **Perfiles**: Características promedio de cada cluster (ej: "Cluster 0: Pacientes jóvenes con bajo riesgo")

### 2. Detección de Anomalías
- **Anomalías detectadas**: ~5% de los datos (ajustable con `EPSILON`)
- **Visualización**: Anomalías destacadas en gráfico 2D
- **Análisis**: Comparación de features entre anomalías y normales

---

## Configuración de Hiperparámetros

Edita `scripts/config.py` para ajustar:

```python
# Clustering
K_MIN = 2                              # Mínimo K a probar
K_MAX = 10                             # Máximo K a probar
OPTIMAL_K = 9                          # K óptimo (actualizar tras ver el codo)

# PCA
N_COMPONENTS = 2                       # Número de componentes

# Detección de Anomalías Gaussiana
GAUSSIAN_FEATURE_SELECTION = 'auto'   # 'auto' o 'manual'
GAUSSIAN_FEATURES_MANUAL = []         # Ejemplo: ['age', 'serum_sodium']
FORCE_GAUSSIAN_TRANSFORM = True       # Aplicar Yeo-Johnson
GAUSSIAN_USE_PERCENTILE = True        # Usar percentil en lugar de epsilon
GAUSSIAN_PERCENTILE = 5               # Porcentaje inferior (menos probable)
EPSILON = 1e-8                        # Alternativa: threshold fijo
```

---

## Teoría de los Algoritmos

### K-Means

**Algoritmo:**
1. Inicializar K centroides aleatorios
2. Asignar cada punto al centroide más cercano
3. Recalcular centroides como media de puntos asignados
4. Repetir hasta convergencia

**Fórmula de distancia:**
```
d(x, μ) = ||x - μ||²
```

**Inercia:**
```
J = Σ ||x⁽ᵢ⁾ - μ_c⁽ᵢ⁾||²
```

---

### PCA

**Objetivo:** Encontrar direcciones de máxima varianza

**Pasos:**
1. Centrar datos (media = 0)
2. Calcular matriz de covarianza Σ
3. Calcular autovectores y autovalores
4. Proyectar datos en los k primeros autovectores

**Proyección:**
```
z = U_reduce^T · x
```

---

### Detección de Anomalías - Modelo Gaussiano

**Modelo:**
```
p(x) = ∏ⱼ p(xⱼ; μⱼ, σⱼ²)
```

**Cada factor:**
```
p(xⱼ; μⱼ, σⱼ²) = (1/√(2πσⱼ²)) · exp(-(xⱼ - μⱼ)²/(2σⱼ²))
```

**Clasificación:**
- Si `p(x) < ε` → Anomalía
- Si `p(x) ≥ ε` → Normal

---

## Troubleshooting

### Problema: "K-Means no converge"
**Solución:** Aumentar `KMEANS_MAX_ITER` en `config.py`

### Problema: "No se detectan anomalías"
**Solución:** Reducir `EPSILON` o usar `ANOMALY_PERCENTILE`

### Problema: "PCA explica poca varianza"
**Solución:** Aumentar `N_COMPONENTS` o usar `0.95` para retener 95% de varianza

### Problema: "Todos los puntos van a un cluster"
**Solución:** Verificar que los datos estén normalizados correctamente

---

## Recursos Adicionales

- [Documentación de scikit-learn](https://scikit-learn.org/stable/)
- [Curso de Machine Learning - Andrew Ng](https://www.coursera.org/learn/machine-learning)
- [Dataset Heart Failure - UCI](https://archive.ics.uci.edu/ml/datasets/Heart+failure+clinical+records)
- [K-Means Clustering - Wikipedia](https://en.wikipedia.org/wiki/K-means_clustering)
- [PCA - Wikipedia](https://en.wikipedia.org/wiki/Principal_component_analysis)

---

## Notas Finales

- **Todos los scripts están comentados** para facilitar el aprendizaje
- **Cada función tiene explicación** de qué implementar
- **Incluye fórmulas matemáticas** de los algoritmos
- **Tips de debugging** en cada archivo

**Objetivo del proyecto:** Aplicar conceptos del curso de forma práctica, no crear código perfecto. ¡Experimenta y aprende!

---

## Autor

Franco - Roadmap IA Médica

---

## Licencia

Este proyecto es de código abierto y está disponible bajo la licencia MIT.
