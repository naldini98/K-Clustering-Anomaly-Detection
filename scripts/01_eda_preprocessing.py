"""
Script 1: Análisis Exploratorio (EDA) y Preprocesamiento
=========================================================
Este script realiza:
1. Carga y exploración inicial de los datos
2. Análisis estadístico y visualización
3. Limpieza de datos (valores faltantes, duplicados)
4. Normalización/estandarización
5. Guardado de datos procesados y scaler

Conceptos del curso aplicados:
- Preprocesamiento de datos
- Normalización con StandardScaler (media=0, std=1)
- Matriz de correlación
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import pickle

# Importar configuraciones del proyecto
import config


# ============================================================================
# 1. CARGA DE DATOS
# ============================================================================
def load_data():
    """
    Carga los datos directamente desde el repositorio UCI ML.
    
    Retorna: DataFrame con todos los datos (features + target)
    """
    # Cargar el dataset desde UCI ML Repository
    from ucimlrepo import fetch_ucirepo 
  
    # Fetch dataset (Heart Failure Clinical Records)
    heart_failure_clinical_records = fetch_ucirepo(id=519) 
    
    # Obtener features (X) y target (y) como DataFrames de pandas
    X = heart_failure_clinical_records.data.features 
    y = heart_failure_clinical_records.data.targets 
    
    # Combinar features y target en un solo DataFrame
    df = pd.concat([X, y], axis=1)

    # Mostrar información básica del dataset
    print("\n--- Información del Dataset ---")
    print(heart_failure_clinical_records.variables) 
    
    # Mostrar dimensiones: número de filas y columnas
    print(f"\nDimensiones del dataset: {df.shape}")
    print(f"  - {df.shape[0]} pacientes (filas)")
    print(f"  - {df.shape[1]} variables (columnas)")
        
    # Mostrar tipos de datos y valores no nulos
    print("\n--- Información de columnas ---")
    print(df.info())
        
    # Mostrar primeras filas para entender la estructura
    print("\n--- Primeras 5 filas del dataset ---")
    print(df.head())
    
    return df



# ============================================================================
# 2. ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# ============================================================================
def explore_data(df):
    """
    Análisis a realizar:
    1. Estadísticas descriptivas (media, std, min, max, cuartiles)
    2. Detección de valores faltantes
    3. Detección de valores duplicados
    4. Distribución de variables (histogramas)
    5. Análisis de correlaciones entre features
    """
    
    # --- 2.1: Estadísticas descriptivas ---
    print("\n--- Estadísticas Descriptivas ---")
    print(df.describe())
    
    # --- 2.2: Valores faltantes ---
    missing_count = df.isnull().sum()
    missing_percent = (df.isnull().mean() * 100).round(2)

    print("\n--- Valores Faltantes por Columna ---")
    missing_df = pd.DataFrame({
        "Valores Nulos": missing_count,
        "Porcentaje (%)": missing_percent
    })
    print(missing_df)
    
    # --- 2.3: Valores duplicados ---
    duplicates = df.duplicated().sum()
    print(f"\n--- Filas Duplicadas ---")
    print(f"Total de filas duplicadas: {duplicates}")
    
    # --- 2.4: Distribución de variables (Histogramas) ---
    print("\n--- Generando Histogramas ---")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"Creando histogramas para {len(numeric_cols)} variables numéricas...")
    
    # Crear una figura con todos los histogramas en subplots
    n_cols = 4
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, n_rows * 7))
    axes = axes.flatten() if len(numeric_cols) > 1 else [axes]
    
    for idx, col in enumerate(numeric_cols):
        sns.histplot(df[col], bins=30, kde=True, color='steelblue', ax=axes[idx])
        axes[idx].set_title(f'Distribución de {col}', fontsize=9, fontweight='bold', pad=25)
        axes[idx].set_xlabel(col, fontsize=8)
        axes[idx].set_ylabel('Frecuencia', fontsize=8)
        axes[idx].tick_params(axis='x', rotation=45, labelsize=7)
        axes[idx].tick_params(axis='y', labelsize=7)
        axes[idx].grid(alpha=0.3)
    
    # Ocultar subplots vacíos
    for idx in range(len(numeric_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.subplots_adjust(top=0.92, bottom=0.12, left=0.05, right=0.98, hspace=1.2, wspace=0.35)
    plt.savefig(f"{config.RESULTS_DIR}/all_histograms.png", dpi=100)
    plt.show()  # Mostrar en pantalla
    plt.close()
    
    print(f" Histogramas guardados y mostrados")
    
    # --- 2.5: Matriz de correlación (Heatmap) ---
    print("\n--- Generando Matriz de Correlación ---")
    corr_matrix = df.corr()
    
    plt.figure(figsize=(14, 11))
    sns.heatmap(corr_matrix, 
                annot=True, 
                fmt=".2f", 
                cmap='coolwarm', 
                square=True,
                linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    plt.title('Matriz de Correlación - Heart Failure Dataset', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f"{config.RESULTS_DIR}/correlation_heatmap.png", dpi=100, bbox_inches='tight')
    plt.show()  # Mostrar en pantalla
    plt.close()
    
    print(f" Matriz de correlación guardada y mostrada")
    print("\n" + "="*70)


# ============================================================================
# 3. LIMPIEZA DE DATOS
# ============================================================================
def clean_data(df):
    """
    Estrategias de limpieza:
    1. Eliminar filas con valores faltantes (si son pocas)
       O imputar con media/mediana (si son muchas)
    2. Eliminar filas duplicadas
    3. Verificar rangos válidos de cada feature (ej: edad > 0)
    4. Manejar outliers extremos si es necesario
    
    Retorna: DataFrame limpio
    """
    
    # Crear una copia para no modificar el original
    df_clean = df.copy()
    filas_iniciales = len(df_clean)
    
    print(f"\n--- Iniciando limpieza (filas iniciales: {filas_iniciales}) ---")
    
    # --- 3.1: Valores faltantes ---
    missing_percent = (df_clean.isnull().sum() / len(df_clean) * 100).max()
    if missing_percent == 0:
        print("No hay valores faltantes")
    elif missing_percent < 5:
        # Opción A: Eliminar filas con NaN
        print(f"Eliminando {missing_percent:.2f}% de filas con NaN (opción A)")
        df_clean = df_clean.dropna()
    else:
        # Opción B: Imputar con media/mediana
        print(f"Imputando valores faltantes ({missing_percent:.2f}%, opción B)")
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                # Calcular sesgo (skewness) para decidir entre mean/median
                skewness = df_clean[col].skew()
                if abs(skewness) < 0.5:
                    # Distribución simétrica -> usar media
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                    print(f"  - {col}: imputado con media (skewness={skewness:.2f})")
                else:
                    # Distribución sesgada -> usar mediana
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                    print(f"  - {col}: imputado con mediana (skewness={skewness:.2f})")
    
    # --- 3.2: Duplicados ---
    duplicates_before = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    duplicates_removed = duplicates_before - len(df_clean)
    
    if duplicates_removed > 0:
        print(f"Eliminadas {duplicates_removed} filas duplicadas")
    else:
        print("No hay filas duplicadas")
    
    # --- 3.3: Validación de rangos ---
    # Verificar que los valores numéricos tengan sentido
    print(f"\nValidación de rangos:")
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        min_val = df_clean[col].min()
        max_val = df_clean[col].max()
        print(f"  - {col}: [{min_val:.2f}, {max_val:.2f}]")
    
    # --- 3.4: Mostrar resumen de limpieza ---
    filas_finales = len(df_clean)
    filas_removidas = filas_iniciales - filas_finales
    
    print(f"\n{'='*60}")
    print(f"RESUMEN DE LIMPIEZA:")
    print(f"  - Filas iniciales: {filas_iniciales}")
    print(f"  - Filas finales: {filas_finales}")
    print(f"  - Filas removidas: {filas_removidas} ({filas_removidas/filas_iniciales*100:.2f}%)")
    print(f"  - Columnas: {df_clean.shape[1]}")
    print(f"{'='*60}")
    
    # Guardar datos limpios
    df_clean.to_csv(config.CLEAN_DATA_FILE, index=False)
    print(f"Datos limpios guardados en: {config.CLEAN_DATA_FILE}")
    
    return df_clean


# ============================================================================
# 4. NORMALIZACIÓN/ESTANDARIZACIÓN
# ============================================================================
def normalize_data(df):
    """
    ¿Por qué normalizar?
    - K-Means es sensible a la escala de las features
    - PCA requiere features en la misma escala
    - Mejora la convergencia de algoritmos
    
    Fórmula: z = (x - μ) / σ
    Donde:
    - x: valor original
    - μ: media de la feature
    - σ: desviación estándar
    - z: valor normalizado
    
    Retorna: DataFrame normalizado y scaler entrenado
    """
    # 4.1: tomar solo columnas numericas (excluyendo el target si es numerico)
    target_col = "DEATH_EVENT"  
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if target_col in numeric_cols:
        numeric_cols = numeric_cols.drop(target_col)
    df_numeric = df[numeric_cols]

    # 4.2: entrenar scaler
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df_numeric)

    # 4.3: reconstruir DataFrame normalizado
    df_normalized = pd.DataFrame(scaled_array, columns=numeric_cols, index=df.index)

    # 4.4: chequeo rapido de medias y desvios
    means = df_normalized.mean().round(3)
    stds = df_normalized.std(ddof=0).round(3)
    print("\nMedias post normalizacion (cercanas a 0):")
    print(means)
    print("\nDesvios post normalizacion (cercanos a 1):")
    print(stds)

    # 4.5: guardar datos normalizados
    df_normalized.to_csv(config.NORMALIZED_DATA_FILE, index=False)
    print(f"Datos normalizados guardados en: {config.NORMALIZED_DATA_FILE}")

    # 4.6: guardar scaler
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"Scaler guardado en: {config.SCALER_PATH}")

    return df_normalized, scaler


# ============================================================================
# 5. FUNCIÓN PRINCIPAL
# ============================================================================
def main():
    """
    Ejecuta todo el pipeline de preprocesamiento en orden.
    """
    print("="*70)
    print("SCRIPT 1: ANÁLISIS EXPLORATORIO Y PREPROCESAMIENTO")
    print("="*70)
    
    # Crear directorios necesarios
    config.create_directories()
    
    # Paso 1: Cargar datos
    print("\n[1/4] Cargando datos...")
    df = load_data()
    
    # Paso 2: Análisis exploratorio
    print("\n[2/4] Realizando análisis exploratorio...")
    explore_data(df)
    
    # Paso 3: Limpieza
    print("\n[3/4] Limpieza de datos...")
    df_clean = clean_data(df)
    
    # Paso 4: Normalización
    print("\n[4/4] Normalizando datos...")
    df_normalized, scaler = normalize_data(df_clean)
    
    print("\n" + "="*70)
    print("PREPROCESAMIENTO COMPLETADO")
    print("="*70)
    print(f"\nArchivos generados:")
    print(f"   - Datos limpios: {config.CLEAN_DATA_FILE}")
    print(f"   - Datos normalizados: {config.NORMALIZED_DATA_FILE}")
    print(f"   - Scaler guardado: {config.SCALER_PATH}")
    print(f"   - Gráficos: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()


# ============================================================================
# NOTAS ADICIONALES Y TIPS
# ============================================================================
"""
CONCEPTOS CLAVE:

1. StandardScaler vs MinMaxScaler:
   - StandardScaler: z = (x - μ) / σ → datos centrados en 0, std=1
   - MinMaxScaler: z = (x - min) / (max - min) → datos entre 0 y 1
   Para K-Means y PCA, StandardScaler es más común.

2. ¿Cuándo eliminar vs imputar valores faltantes?
   - Eliminar: si < 5% de datos tienen NaN
   - Imputar: si > 5% de datos tienen NaN
   - Media: si distribución es simétrica (normal)
   - Mediana: si hay outliers o distribución sesgada

3. Matriz de correlación:
   - Correlación cercana a +1: relación positiva fuerte
   - Correlación cercana a -1: relación negativa fuerte
   - Correlación cercana a 0: no hay relación lineal
   - Si dos features tienen correlación > 0.9, considera eliminar una

4. Detección de outliers:
   - Método IQR: valores fuera de [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
   - Z-score: valores con |z| > 3 son outliers extremos
   - Para este proyecto, no es crítico eliminar outliers si el dataset es pequeño

ORDEN DE OPERACIONES:
1. Cargar datos → 2. Explorar → 3. Limpiar → 4. Normalizar → 5. Guardar
NUNCA normalizar antes de limpiar (los NaN arruinarán el scaler)

DEBUGGING TIPS:
- Si StandardScaler falla: verifica que no haya NaN en los datos
- Si la correlación no se visualiza bien: ajusta el figsize y colormap
- Si los histogramas se ven mal: ajusta el número de bins
"""
