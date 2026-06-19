"""
Module utilitaire : chargement de la configuration et fixation des graines aléatoires.
"""
import random
import os
import yaml
import numpy as np
from typing import Dict, Any


def load_config(path: str = "configs/config.yaml") -> Dict[str, Any]:
    """Charge et retourne le fichier de configuration YAML.

    Args:
        path: Chemin vers le fichier YAML (relatif à la racine du projet).

    Returns:
        Dictionnaire Python représentant la configuration complète.

    Raises:
        FileNotFoundError: Si le fichier YAML est introuvable au chemin spécifié.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : '{path}'. "
            "Vérifiez que vous lancez le script depuis la racine du projet."
        )
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int) -> None:
    """Fixe toutes les graines aléatoires pour garantir la reproductibilité.

    Cible simultanément : random (stdlib), NumPy et la variable d'environnement
    PYTHONHASHSEED afin que chaque source d'aléatoire soit contrôlée.

    Args:
        seed: Entier servant de graine universelle (recommandé : 42).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
