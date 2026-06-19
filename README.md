# Air Quality Stability

Projet scientifique reproductible développé dans le cadre du module **Science des Données et Calcul Scientifique Avancé** (D1 — Session 2026).

Ce dépôt démontre les bonnes pratiques d'ingénierie de la reproductibilité et les concepts fondamentaux de stabilité numérique (IEEE 754, conditionnement, décompositions matricielles).

---

## Architecture du projet

```
air_quality_stability/
├── src/
│   ├── main.py            # Orchestrateur principal du pipeline
│   ├── preprocessing.py   # Nettoyage, imputation, partitionnement
│   ├── utils.py           # load_config() et set_seed()
│   └── stability.py       # Exercices de stabilité numérique (6.1, 6.2, 6.3)
├── tests/
│   └── test_preprocessing.py  # Tests unitaires pytest
├── configs/
│   └── config.yaml        # Tous les hyperparamètres externalisés
├── data/
│   └── .gitkeep           # Préserve l'architecture sans versionner les données
├── environment.yml
├── .gitignore
└── README.md
```

---

## Installation et utilisation

### 1. Créer l'environnement conda/mamba

```bash
mamba env create -f environment.yml
```

### 2. Activer l'environnement

```bash
mamba activate air_quality_stability
```

### 3. Exécuter le pipeline complet (une seule commande)

```bash
python -m src.main
```

### 4. Lancer les tests unitaires

```bash
pytest tests/ -v
```

---

## Reproductibilité

Tous les paramètres (graine aléatoire, taille du jeu de test, seuils de prétraitement) sont centralisés dans `configs/config.yaml`. Aucune valeur n'est codée en dur dans les scripts Python.

Le backend Matplotlib est forcé à `Agg` avant tout import de `pyplot`, ce qui garantit l'absence d'erreurs graphiques en environnement serveur ou conteneurisé.

---

## Réponses aux questions de réflexion (Section 8.1)

### Question 1 — Analyse algorithmique : ratio de gain de temps (Exercice 6.3)

Le solveur direct `np.linalg.solve` est typiquement **1,5 à 3 fois plus rapide** que l'inversion explicite via `np.linalg.inv`.

**Justification par les Flops :**

| Méthode | Opérations flottantes |
|---|---|
| Inversion explicite (`inv(A) @ b`) | Factorisation LU : ~(2/3)·n³ + back-substitution : ~n² pour trouver A⁻¹, **puis** une multiplication matrice-vecteur A⁻¹b : ~2n² → coût total ≈ **(2n³)/3 + 2n²** flops, plus le stockage intermédiaire de A⁻¹ (n² flottants) |
| Factorisation directe (`solve(A, b)`) | Factorisation LU unique : ~(2/3)·n³, puis résolution par substitution avant/arrière : ~2n² → coût total ≈ **(2n³)/3 + 2n²** flops, **sans** matrice intermédiaire |

En théorie, le nombre de Flops est similaire, mais en pratique `solve` est plus rapide car :
- Il évite d'allouer et de stocker la matrice inverse entière (n² flottants supplémentaires).
- Les bibliothèques LAPACK optimisent le chemin direct plus agressivement.
- L'inversion explicite accumule davantage d'erreurs d'arrondi intermédiaires.

### Question 2 — Interprétation mathématique : chiffres significatifs perdus

Si **κ(A) = 10¹³** et **ε_mach ≈ 10⁻¹⁶**, la borne d'erreur relative sur la solution est :

```
‖δx‖/‖x‖ ≤ κ(A) · ε_mach = 10¹³ × 10⁻¹⁶ = 10⁻³
```

La solution x est donc fiable à **environ 3 chiffres significatifs** (les 13 premiers chiffres décimaux sont potentiellement entachés d'erreur numérique). Les **13 derniers chiffres** affichés par la machine ne sont pas mathématiquement exacts : ils représentent du **bruit numérique**, c'est-à-dire des erreurs d'arrondi amplifiées par le mauvais conditionnement de la matrice. Les utiliser dans une décision serait une erreur épistémique grave.

Règle pratique : le nombre de chiffres significatifs perdus est **log₁₀(κ(A))**, soit ici 13 chiffres perdus sur les 16 que peut représenter un `float64`.

### Question 3 — Éthique et rigueur : modification directe d'un fichier de données brutes

La modification directe, manuelle et non documentée d'un fichier de données brutes constitue une **faute de méthode scientifique majeure** pour trois raisons fondamentales :

1. **Irréversibilité et perte de traçabilité** : les données brutes sont la seule preuve de ce que l'instrument de mesure a réellement capturé. Les modifier sans laisser de trace détruit cette preuve et rend impossible tout audit ultérieur.

2. **Non-reproductibilité** : tout résultat scientifique doit être reproductible par un tiers à partir des données originales et du code documenté. Une modification silencieuse brise cette chaîne causale : personne ne peut reconstituer le chemin entre la mesure et le résultat.

3. **Risque de biais involontaire (p-hacking)** : même avec les meilleures intentions, modifier des données en connaissant déjà les résultats attendus introduit un biais de confirmation. Toute transformation doit être encodée dans un script versionné (Git), reproductible et soumis à revue par les pairs.

La bonne pratique est de conserver les données brutes intactes dans `data/` (exclu du versionnement par `.gitignore`) et d'appliquer **toutes les transformations dans le code** (`preprocessing.py`), lui-même versionné et testé.
