# Inicio Rápido

Guía de 5 minutos para ejecutar el proyecto.

## Requisitos Previos
- Python 3.8+
- pip

## Instalación Rápida

```bash
# 1. Clonar el repositorio
git clone <tu-repo-url>
cd 02_segmentacion_anomalias

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar pipeline completo
cd scripts
python 01_eda_preprocessing.py
python 02_clustering_kmeans.py
python 03_pca_anomalies.py
```

## ¿Qué hace cada script?

### 01_eda_preprocessing.py
- Tiempo: ~30 segundos
- Lee: `data/raw/heart_failure_clinical_records_dataset.csv`
- Genera: datos limpios, normalizados, gráfico de correlación
- Revisa: `results/correlacion_features.png`

### 02_clustering_kmeans.py
- Tiempo: ~1 minuto
- Lee: datos normalizados
- Genera: modelo K-Means, gráficos de clustering
- Revisa: `results/elbow_method.png` → ajusta `OPTIMAL_K` en `config.py`

### 03_pca_anomalies.py
- Tiempo: ~10 segundos
- Lee: datos normalizados
- Genera: detección de anomalías gaussiana
- Revisa: `results/anomalies_detected.png`

## Personalización Rápida

Edita `scripts/config.py`:

```python
# Cambiar número de clusters
OPTIMAL_K = 5

# Ajustar sensibilidad de anomalías
GAUSSIAN_PERCENTILE = 10  # 10% más extremos

# Elegir features manualmente
GAUSSIAN_FEATURE_SELECTION = 'manual'
GAUSSIAN_FEATURES_MANUAL = ['age', 'serum_sodium']
```

## Problemas Comunes

### Error: "No module named 'sklearn'"
```bash
pip install scikit-learn
```

### Error: "File not found: heart_failure..."
El dataset debe estar en `data/raw/`. Verifica el nombre del archivo.

### Gráficos no se guardan
Revisa que la carpeta `results/` exista. El script debería crearla automáticamente.
