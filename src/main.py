"""
Orchestrateur principal du pipeline scientifique air_quality_stability.

Ordre d'exécution :
    1. Chargement de la configuration YAML externalisée.
    2. Fixation universelle des graines aléatoires (reproductibilité).
    3. Chargement et nettoyage des données.
    4. Partitionnement et standardisation.
    5. Exécution des exercices de stabilité numérique.

Utilisation :
    python -m src.main
"""
import sys
import os
import matplotlib
# Le backend 'Agg' doit être déclaré AVANT tout import de matplotlib.pyplot
# pour éviter les erreurs d'affichage en environnement serveur/conteneurisé.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402 — import volontairement après .use()

from src.utils import load_config, set_seed
from src.preprocessing import clean_data, split_and_scale
from src.stability import run_all as run_stability


def main() -> None:
    """Point d'entrée unique du pipeline scientifique."""

    # --- 1. Chargement de la configuration externalisée ---
    config = load_config("configs/config.yaml")

    # --- 2. Fixation universelle des graines ---
    set_seed(config["project"]["random_seed"])

    print(f"[RUN] Démarrage du pipeline — projet : {config['project']['name']}")
    print(f"[RUN] Graine aléatoire universelle fixée à : {config['project']['random_seed']}")

    # --- 3. Chargement des données brutes ---
    raw_path = config["data"]["raw_path"]

    if not os.path.exists(raw_path):
        # En l'absence de données réelles, on génère un jeu synthétique
        print(f"[WARN] Fichier '{raw_path}' introuvable — génération de données synthétiques.")
        import numpy as np
        import pandas as pd

        rng = np.random.RandomState(config["project"]["random_seed"])
        n_samples = 500
        df = pd.DataFrame({
            "no2":      rng.normal(40, 15, n_samples),
            "o3":       rng.normal(60, 20, n_samples),
            "temp":     rng.normal(18, 8, n_samples),
            "humidity": rng.normal(65, 12, n_samples),
            "pm25":     rng.normal(25, 10, n_samples),
        })
        # Injection de valeurs manquantes pour tester l'imputation
        mask = rng.rand(n_samples) < 0.05
        df.loc[mask, "no2"] = float("nan")
    else:
        import pandas as pd
        df = pd.read_csv(raw_path)
        print(f"[DATA] Données chargées : {df.shape[0]} lignes × {df.shape[1]} colonnes.")

    # --- 4. Nettoyage : imputation + clipping IQR ---
    print("[PREPROCESS] Nettoyage des données...")
    df_clean = clean_data(df, config)
    print(f"[PREPROCESS] NaN résiduels après nettoyage : {df_clean.isnull().sum().sum()}")

    # --- 5. Partitionnement et standardisation ---
    print("[PREPROCESS] Partitionnement train/test et standardisation...")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df_clean, config)
    print(f"[DATA] Train : {X_train.shape} | Test : {X_test.shape}")

    # --- 6. Exercices de stabilité numérique ---
    run_stability()

    print("[RUN] Pipeline terminé avec succès.")


if __name__ == "__main__":
    main()
