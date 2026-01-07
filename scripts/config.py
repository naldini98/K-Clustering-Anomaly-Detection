"""
Archivo de Configuración del Proyecto
======================================
Centraliza todas las rutas, hiperparámetros y constantes para facilitar
el mantenimiento y evitar valores hardcodeados en los scripts.
"""

from pathlib import Path

# ============================================================================
# RUTAS DEL PROYECTO
# ============================================================================
# Ruta base del proyecto (directorio raíz)
BASE_DIR = Path(__file__).parent.parent

# Rutas de datos
DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

# Archivos de datos específicos
RAW_DATA_FILE = RAW_DATA_DIR / 'heart_failure_clinical_records_dataset.csv'
CLEAN_DATA_FILE = PROCESSED_DATA_DIR / 'data_clean.csv'
NORMALIZED_DATA_FILE = PROCESSED_DATA_DIR / 'data_normalized.csv'

# Rutas de modelos (archivos .pkl serializados)
MODELS_DIR = BASE_DIR / 'models'
SCALER_PATH = MODELS_DIR / 'scaler.pkl'
KMEANS_PATH = MODELS_DIR / 'kmeans_model.pkl'
PCA_PATH = MODELS_DIR / 'pca_model.pkl'

# Rutas de resultados (gráficos y archivos de análisis)
RESULTS_DIR = BASE_DIR / 'results'
CORRELATION_PLOT = RESULTS_DIR / 'correlacion_features.png'
ELBOW_PLOT = RESULTS_DIR / 'elbow_method.png'
CLUSTERS_2D_PLOT = RESULTS_DIR / 'clusters_visualization_2d.png'
CLUSTER_PROFILES_CSV = RESULTS_DIR / 'cluster_profiles.csv'
PCA_VARIANCE_PLOT = RESULTS_DIR / 'pca_variance_explained.png'
ANOMALIES_PLOT = RESULTS_DIR / 'anomalies_detected.png'
SILHOUETTE_PLOT = RESULTS_DIR / 'silhouette_scores.png'
PCA_BIPLOT = RESULTS_DIR / 'pca_biplot_features.png'
PCA_LOADINGS_CSV = RESULTS_DIR / 'pca_feature_loadings.csv'


# ============================================================================
# COLUMNAS A EXCLUIR EN TAREAS NO SUPERVISADAS
# ============================================================================
# Etiquetas o columnas de tiempo que podrían sesgar clustering/PCA
EXCLUDE_COLUMNS_UNSUPERVISED = ['death_event', 'DEATH_EVENT']
EXCLUDE_TIME_FROM_UNSUPERVISED = True  # excluir 'time' si existe


# ============================================================================
# HIPERPARÁMETROS DE PREPROCESAMIENTO
# ============================================================================
# Umbral para considerar un valor como faltante (además de NaN)
MISSING_VALUE_THRESHOLD = -999

# Random state para reproducibilidad en splits y algoritmos aleatorios
RANDOM_STATE = 42


# ============================================================================
# HIPERPARÁMETROS DE CLUSTERING (K-Means)
# ============================================================================
# Rango de clusters a evaluar con el método del codo
# Se probará desde K_MIN hasta K_MAX clusters
K_MIN = 2
K_MAX = 10

# Número óptimo de clusters (puede ajustarse tras el codo o silhouette)
OPTIMAL_K = 9

# Número máximo de iteraciones para K-Means
KMEANS_MAX_ITER = 300

# Número de veces que se ejecutará K-Means con diferentes centroides iniciales
KMEANS_N_INIT = 50


# ============================================================================
# HIPERPARÁMETROS DE PCA
# ============================================================================
# Número de componentes principales a retener
# Opción 1: Especificar un número fijo (ej: 2 para visualización 2D)
N_COMPONENTS = 2

# Opción 2: Especificar un porcentaje de varianza a explicar (ej: 0.95 = 95%)
# Si descomentas esta línea, asegúrate de comentar N_COMPONENTS
# N_COMPONENTS = 0.95


# ============================================================================
# HIPERPARÁMETROS DE DETECCIÓN DE ANOMALÍAS
# ============================================================================
# Detección Gaussiana en 2 features
# Selección de features: 'auto' (elige las más cercanas a normales), 'manual'
GAUSSIAN_FEATURE_SELECTION = 'auto'
GAUSSIAN_FEATURES_MANUAL = []  # ejemplo: ['serum_sodium', 'platelets']

# Forzar gausianidad con PowerTransformer (Yeo-Johnson)
FORCE_GAUSSIAN_TRANSFORM = True

# Umbral epsilon (ε) para clasificar una observación como anomalía
# Si p(x) < EPSILON, entonces x es una anomalía (solo si no se usa percentil)
EPSILON = 1e-8

# Alternativamente, usar percentil sobre P(x) para marcar las de menor probabilidad
GAUSSIAN_USE_PERCENTILE = True
GAUSSIAN_PERCENTILE = 5  # Porcentaje inferior (puntos menos probables)


# ============================================================================
# PARÁMETROS DE VISUALIZACIÓN
# ============================================================================
# Tamaño de figuras por defecto (ancho, alto) en pulgadas
FIGURE_SIZE = (10, 6)

# DPI para guardar imágenes de alta calidad
DPI = 300

# Estilo de gráficos (puedes usar 'seaborn', 'ggplot', 'fivethirtyeight', etc.)
PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# Paleta de colores para clusters (tab10 da 10 colores bien contrastados)
COLOR_PALETTE = 'tab10'


# ============================================================================
# FUNCIONES AUXILIARES
# ============================================================================
def create_directories():
    """
    Crea todas las carpetas necesarias si no existen.
    Llamar esta función al inicio del pipeline para asegurar que
    todas las rutas estén disponibles.
    """
    directories = [
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        RESULTS_DIR
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def print_config():
    """
    Imprime la configuración actual del proyecto.
    Útil para debugging y verificar que las rutas sean correctas.
    """
    print("=" * 70)
    print("CONFIGURACIÓN DEL PROYECTO")
    print("=" * 70)
    print(f"\nDirectorio Base: {BASE_DIR}")
    print(f"\nDatos RAW: {RAW_DATA_FILE}")
    print(f"Datos Limpios: {CLEAN_DATA_FILE}")
    print(f"Datos Normalizados: {NORMALIZED_DATA_FILE}")
    print(f"\nModelos:")
    print(f"   - Scaler: {SCALER_PATH}")
    print(f"   - K-Means: {KMEANS_PATH}")
    print(f"   - PCA: {PCA_PATH}")
    print(f"\nResultados: {RESULTS_DIR}")
    print(f"\nHiperparámetros:")
    print(f"   - Rango K: [{K_MIN}, {K_MAX}]")
    print(f"   - K Óptimo: {OPTIMAL_K}")
    print(f"   - Componentes PCA: {N_COMPONENTS}")
    print(f"   - Epsilon: {EPSILON}")
    print("=" * 70)


if __name__ == "__main__":
    # Si ejecutas este archivo directamente, creará las carpetas y mostrará la config
    create_directories()
    print_config()
