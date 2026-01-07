"""
Script 3: Detección de Anomalías (Gaussiana en 2 features)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import normaltest
from sklearn.preprocessing import PowerTransformer
import config

config.create_directories()

# Cargar y preparar datos
df = pd.read_csv(config.NORMALIZED_DATA_FILE)
cols_to_drop = [c for c in config.EXCLUDE_COLUMNS_UNSUPERVISED if c in df.columns]
if config.EXCLUDE_TIME_FROM_UNSUPERVISED and 'time' in df.columns:
    cols_to_drop.append('time')
df = df.drop(columns=cols_to_drop).dropna()

# Selección de dos features
columns = df.columns.tolist()
if config.GAUSSIAN_FEATURE_SELECTION == 'manual' and len(config.GAUSSIAN_FEATURES_MANUAL) == 2:
    selected_features = [f for f in config.GAUSSIAN_FEATURES_MANUAL if f in df.columns][:2]
else:
    normality = []
    for col in columns:
        if df[col].std() < 1e-12:
            continue
        stat, p = normaltest(df[col].values)
        normality.append((col, p))
    normality.sort(key=lambda x: x[1], reverse=True)
    selected_features = [normality[0][0], normality[1][0]]

X_sel = df[selected_features].values
if config.FORCE_GAUSSIAN_TRANSFORM:
    pt = PowerTransformer(method='yeo-johnson', standardize=True)
    X_sel = pt.fit_transform(X_sel)

# Probabilidad gaussiana
mu = X_sel.mean(axis=0)
sigma = X_sel.std(axis=0)
sigma[sigma < 1e-8] = 1e-8
log_probs = -0.5 * np.log(2 * np.pi * sigma ** 2) - ((X_sel - mu) ** 2) / (2 * sigma ** 2)
log_p = log_probs.sum(axis=1)
p_x = np.exp(log_p)

if config.GAUSSIAN_USE_PERCENTILE:
    px_thr = np.percentile(p_x, config.GAUSSIAN_PERCENTILE)
    is_anomaly = p_x <= px_thr
else:
    is_anomaly = p_x < config.EPSILON

# Visualización
df_plot = pd.DataFrame({selected_features[0]: X_sel[:, 0],
                        selected_features[1]: X_sel[:, 1],
                        'Anomaly': is_anomaly.astype(int),
                        'P_x': p_x})

plt.figure(figsize=config.FIGURE_SIZE)
normal = df_plot[df_plot['Anomaly'] == 0]
anomalies = df_plot[df_plot['Anomaly'] == 1]
plt.scatter(normal[selected_features[0]], normal[selected_features[1]], c='blue', s=40, alpha=0.6, label='Normal')
plt.scatter(anomalies[selected_features[0]], anomalies[selected_features[1]], c='red', s=100, marker='X', label='Anomalía')
plt.title('Detección de Anomalías (Gaussiana en 2 Features)')
plt.xlabel(selected_features[0]); plt.ylabel(selected_features[1])
plt.legend(); plt.tight_layout()
plt.savefig(config.ANOMALIES_PLOT, dpi=config.DPI)
plt.close()

print(f"Features usadas: {selected_features}")
print(f"Anomalías: {int(is_anomaly.sum())} ({100*is_anomaly.mean():.1f}%)")
print(f"Rango P(x): [{p_x.min():.2e}, {p_x.max():.2e}]")
