"""
Tests unitaires pour le module src.preprocessing.

Vérifient deux propriétés fondamentales :
    1. Reproductibilité : deux appels à split_and_scale avec la même graine
       produisent exactement le même partitionnement.
    2. Imputation médiane : clean_data supprime tous les NaN sans modifier
       les lignes complètes.
"""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import clean_data, split_and_scale


# ---------------------------------------------------------------------------
# Fixture : configuration minimale réutilisée dans tous les tests
# ---------------------------------------------------------------------------

@pytest.fixture
def config_base():
    """Retourne une configuration de test auto-suffisante."""
    return {
        "data": {
            "target_column": "pm25",
            "test_size": 0.2,
        },
        "project": {
            "random_seed": 42,
        },
        "preprocessing": {
            "handle_missing": "median",
            "outlier_threshold": 1.5,
            "scale_features": True,
        },
    }


@pytest.fixture
def df_simple():
    """DataFrame de 100 lignes sans valeurs manquantes."""
    return pd.DataFrame({
        "feature1": range(100),
        "feature2": [float(i) * 0.5 for i in range(100)],
        "pm25":     range(100),
    })


# ---------------------------------------------------------------------------
# Test 1 — Reproductibilité du partitionnement
# ---------------------------------------------------------------------------

def test_split_reproducibility(df_simple, config_base):
    """Deux appels successifs avec la même graine produisent des matrices identiques."""
    X_train1, X_test1, y_train1, y_test1, _ = split_and_scale(df_simple, config_base)
    X_train2, X_test2, y_train2, y_test2, _ = split_and_scale(df_simple, config_base)

    np.testing.assert_array_equal(X_train1, X_train2,
                                  err_msg="X_train diffère entre deux appels identiques.")
    np.testing.assert_array_equal(X_test1, X_test2,
                                  err_msg="X_test diffère entre deux appels identiques.")
    np.testing.assert_array_equal(y_train1, y_train2,
                                  err_msg="y_train diffère entre deux appels identiques.")
    np.testing.assert_array_equal(y_test1, y_test2,
                                  err_msg="y_test diffère entre deux appels identiques.")


# ---------------------------------------------------------------------------
# Test 2 — Imputation médiane : aucun NaN ne subsiste après clean_data
# ---------------------------------------------------------------------------

def test_clean_data_no_nan_after_median_imputation(config_base):
    """Après clean_data, le DataFrame ne doit contenir aucune valeur manquante."""
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "feature1": rng.randn(50).tolist(),
        "feature2": rng.randn(50).tolist(),
        "pm25":     rng.randn(50).tolist(),
    })
    # Injection de NaN dans les deux premières colonnes
    df.loc[[3, 7, 15], "feature1"] = np.nan
    df.loc[[1, 22], "feature2"] = np.nan

    assert df.isnull().any().any(), "Précondition : le DataFrame doit contenir des NaN."

    df_clean = clean_data(df, config_base)

    assert not df_clean.isnull().any().any(), \
        "Des valeurs NaN subsistent après clean_data avec stratégie 'median'."


# ---------------------------------------------------------------------------
# Test 3 — Imputation médiane : la valeur imputée est bien la médiane
# ---------------------------------------------------------------------------

def test_clean_data_imputes_correct_median(config_base):
    """La valeur imputée doit être la médiane calculée sur les valeurs non-NaN."""
    valeurs = [1.0, 2.0, 3.0, np.nan, 5.0]
    df = pd.DataFrame({
        "feature1": valeurs,
        "pm25":     [10.0] * 5,
    })
    mediane_attendue = pd.Series([1.0, 2.0, 3.0, 5.0]).median()  # = 2.5

    df_clean = clean_data(df, config_base)

    assert df_clean.loc[3, "feature1"] == pytest.approx(mediane_attendue), (
        f"Valeur imputée incorrecte : attendu {mediane_attendue}, "
        f"obtenu {df_clean.loc[3, 'feature1']}."
    )


# ---------------------------------------------------------------------------
# Test 4 — Clipping IQR : les valeurs extremes sont bien bornées
# ---------------------------------------------------------------------------

def test_clean_data_clips_outliers(config_base):
    """Les valeurs situées au-delà de threshold×IQR doivent être clippées."""
    # Série normale avec deux outliers extrêmes
    valeurs = [10.0] * 20 + [1000.0, -1000.0]
    df = pd.DataFrame({
        "feature1": valeurs,
        "pm25":     [0.0] * 22,
    })
    df_clean = clean_data(df, config_base)

    # Après clipping, aucune valeur ne doit dépasser les bornes IQR
    Q1 = pd.Series(valeurs).quantile(0.25)
    Q3 = pd.Series(valeurs).quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - config_base["preprocessing"]["outlier_threshold"] * IQR
    upper = Q3 + config_base["preprocessing"]["outlier_threshold"] * IQR

    assert df_clean["feature1"].max() <= upper, "Un outlier haut n'a pas été clippé."
    assert df_clean["feature1"].min() >= lower, "Un outlier bas n'a pas été clippé."
