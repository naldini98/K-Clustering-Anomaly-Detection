"""
Utilidades comunes para cargar datos normalizados y preparar matrices.
"""

import pandas as pd
from typing import Tuple
import config


def load_unsupervised_df() -> pd.DataFrame:
    """Carga el CSV normalizado y excluye columnas no deseadas.
    - Excluye `config.EXCLUDE_COLUMNS_UNSUPERVISED` y opcionalmente `time`.
    - Elimina filas con NaN.
    """
    config.create_directories()
    df = pd.read_csv(config.NORMALIZED_DATA_FILE)

    cols_to_drop = list(config.EXCLUDE_COLUMNS_UNSUPERVISED)
    if getattr(config, 'EXCLUDE_TIME_FROM_UNSUPERVISED', False) and 'time' in df.columns:
        cols_to_drop.append('time')
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    if df.isna().sum().sum() > 0:
        df = df.dropna()

    return df


def get_X_matrix(df: pd.DataFrame):
    """Convierte un DataFrame en matriz numpy (solo valores)."""
    return df.values
