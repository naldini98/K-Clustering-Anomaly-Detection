"""
Script 2: K-Means Clustering
Aplicar K-Means sobre matriz X de features normalizados
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import pickle

import config

# Asegura que existen las carpetas de salida antes de guardar modelos/gráficos
config.create_directories()

# ==============================================================================
# PASO 1: CARGAR Y PREPARAR DATOS
# ==============================================================================
#   1. Lee el dataset normalizado desde config.NORMALIZED_DATA_FILE.
#   2. Excluye columnas no usadas en aprendizaje no supervisado (y time si aplica).
#   3. Elimina filas con valores faltantes y deja solo la matriz numérica X.
df = pd.read_csv(config.NORMALIZED_DATA_FILE)                    
cols_to_drop = [col for col in config.EXCLUDE_COLUMNS_UNSUPERVISED if col in df.columns]          
if config.EXCLUDE_TIME_FROM_UNSUPERVISED and 'time' in df.columns: 
    cols_to_drop.append('time')                                   
df = df.drop(columns=cols_to_drop)                                
df = df.dropna()                                                   
X = df.values                                                      

# ==============================================================================
# PASO 2: MÉTODO DEL CODO (Elbow Method)
# ==============================================================================
#   1. Itera sobre valores de K en el rango definido en config.
#   2. Entrena KMeans para cada K, almacena inercia y silhouette (calidad de separación).
#   3. Grafica K vs inercia y K vs silhouette para guiar la elección de K óptimo.
ks = list(range(config.K_MIN, config.K_MAX + 1))
inertias = []
silhouette_scores = []
for k in ks:
    km = KMeans(n_clusters=k,
                random_state=config.RANDOM_STATE,
                max_iter=config.KMEANS_MAX_ITER,
                n_init=config.KMEANS_N_INIT)
    km.fit(X)
    inertias.append(km.inertia_)
    if k > 1:                                                      # Silhouette requiere al menos 2 clusters
        silhouette_scores.append(silhouette_score(X, km.labels_))
    else:
        silhouette_scores.append(np.nan)
plt.figure(figsize=config.FIGURE_SIZE)
plt.plot(ks, inertias, marker='o')
plt.title('Método del Codo')
plt.xlabel('K'); plt.ylabel('Inercia')
plt.grid(True, axis='y', alpha=0.5)
plt.tight_layout(); plt.savefig(config.ELBOW_PLOT, dpi=config.DPI)
plt.close()

plt.figure(figsize=config.FIGURE_SIZE)
plt.plot(ks, silhouette_scores, marker='o')
plt.title('Silhouette vs K')
plt.xlabel('K'); plt.ylabel('Silhouette')
plt.grid(True, axis='y', alpha=0.5)
plt.tight_layout(); plt.savefig(config.SILHOUETTE_PLOT, dpi=config.DPI)
plt.close()

best_k_silhouette = ks[int(np.nanargmax(silhouette_scores))]
best_sil_score = np.nanmax(silhouette_scores)
print(f"Mejor K por silhouette: {best_k_silhouette} (score={best_sil_score:.3f})")

# ==============================================================================
# PASO 3: ENTRENAR K-MEANS CON K ÓPTIMO
# ==============================================================================
#   1. Usa el K recomendado por silhouette (si existe); si no, recurre a config.OPTIMAL_K.
#   2. Ajusta el modelo sobre X y obtiene las etiquetas de cluster.
#   3. Guarda el modelo entrenado en disco para uso posterior.
selected_k = best_k_silhouette if not np.isnan(np.nanmax(silhouette_scores)) else config.OPTIMAL_K
print(f"Entrenando KMeans con K={selected_k}")
kmeans = KMeans(n_clusters=selected_k,
                random_state=config.RANDOM_STATE,
                max_iter=config.KMEANS_MAX_ITER,
                n_init=config.KMEANS_N_INIT)
kmeans.fit(X)
labels = kmeans.labels_
with open(config.KMEANS_PATH, 'wb') as f:
    pickle.dump(kmeans, f)

# Reporte en consola: por qué se eligió este K y qué distorsión (inercia) logró
selected_silhouette = silhouette_scores[ks.index(selected_k)] if selected_k in ks else np.nan
distortion = kmeans.inertia_
avg_distortion = distortion / len(X)
print(f"Resumen clustering -> K={selected_k}; silhouette={selected_silhouette:.3f}; "
    f"distorsion(total)={distortion:,.0f}; distorsion_promedio={avg_distortion:.3f}")

# ==============================================================================
# PASO 4: VISUALIZAR CLUSTERS EN 2D CON PCA
# ==============================================================================
# Función: sklearn.decomposition.PCA
#   1. Reduce a 2D los datos X con PCA para poder visualizarlos.
#   2. Grafica puntos coloreados por cluster y marca los centroides en el plano.
#   3. Guarda la figura resultante en config.CLUSTERS_2D_PLOT.
# Variables: pca (modelo), X_pca (datos proyectados), labels (etiquetas)
pca = PCA(n_components=2, random_state=config.RANDOM_STATE)     
X_pca = pca.fit_transform(X)                                    
df_plot = pd.DataFrame({'PC1': X_pca[:, 0],                     
                         'PC2': X_pca[:, 1],                      
                         'Cluster': labels})                      
plt.figure(figsize=config.FIGURE_SIZE)                            
sns.scatterplot(data=df_plot, x='PC1', y='PC2',                 
                hue='Cluster', palette=config.COLOR_PALETTE, s=40)
centers_2d = pca.transform(kmeans.cluster_centers_)              
plt.scatter(centers_2d[:, 0], centers_2d[:, 1],                  
            c='black', s=120, marker='X', label='Centroides')
plt.title('Clusters en 2D (PCA)')                                  
plt.legend(); plt.tight_layout()                                 
plt.savefig(config.CLUSTERS_2D_PLOT, dpi=config.DPI)             
plt.close()                                                    