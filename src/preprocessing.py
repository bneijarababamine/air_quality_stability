"""
Module de prétraitement des données.

Étapes du pipeline :
    1. Imputation des valeurs manquantes par la médiane.
    2. Clipping des outliers par la méthode de l'écart interquartile (IQR).
    3. Partitionnement train/test et standardisation des features.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any


def clean_data(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Nettoie un DataFrame brut : imputation médiane puis clipping IQR.

    Args:
        df: DataFrame brut contenant potentiellement des NaN et des outliers.
        config: Dictionnaire de configuration (clés 'preprocessing' et 'data').

    Returns:
        DataFrame nettoyé, sans valeurs manquantes et sans outliers extrêmes.
    """
    df_clean = df.copy()
    handle_missing = config["preprocessing"]["handle_missing"]

    # --- 1. Gestion des valeurs manquantes ---
    for col in df_clean.columns:
        if df_clean[col].isnull().any():
            if handle_missing == "median":
                # Imputation par la médiane : robuste aux distributions asymétriques
                mediane = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(mediane)

    # --- 2. Clipping des outliers par la méthode IQR ---
    threshold = config["preprocessing"]["outlier_threshold"]
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        # La colonne cible n'est jamais clippée
        if col != config["data"]["target_column"]:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            # Bornes de clipping : [Q1 - k*IQR, Q3 + k*IQR]
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            # Les valeurs hors bornes sont ramenées aux bornes (clipping)
            df_clean[col] = df_clean[col].clip(lower, upper)

    return df_clean


def split_and_scale(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Sépare le jeu de données en ensembles train/test et standardise les features.

    La graine aléatoire est lue depuis la configuration pour garantir
    qu'un même appel avec la même config produit toujours le même résultat.

    Args:
        df: DataFrame nettoyé (issu de clean_data).
        config: Dictionnaire de configuration.

    Returns:
        Tuple (X_train, X_test, y_train, y_test, scaler) où :
            - X_train, X_test : matrices de features (standardisées si demandé).
            - y_train, y_test : vecteurs cibles (non transformés).
            - scaler : objet StandardScaler ajusté sur X_train (ou None).
    """
    target_col = config["data"]["target_column"]
    test_size = config["data"]["test_size"]
    seed = config["project"]["random_seed"]
    scale = config["preprocessing"]["scale_features"]

    X = df.drop(columns=[target_col]).values
    y = df[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    scaler = None
    if scale:
        # Le scaler est ajusté uniquement sur l'ensemble d'entraînement
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler
