"""
Module de stabilité numérique.

Implémente les trois exercices du TP sur l'arithmétique IEEE 754 et l'algèbre linéaire :
    - Exercice 1 : Sommation naïve vs Sommation de Kahan.
    - Exercice 2 : Sensibilité d'un système linéaire mal conditionné.
    - Exercice 3 : Inversion explicite vs Factorisation directe (np.linalg.solve).
"""
import time
import numpy as np


# ===========================================================================
# Exercice 6.1 — Horizon de visibilité numérique et non-associativité
# ===========================================================================

def sommation_naive(tableau: list) -> float:
    """Additionne les éléments d'un tableau avec l'algorithme naïf.

    Les erreurs d'arrondi s'accumulent à chaque itération : quand un grand
    nombre et un très petit nombre sont additionnés, les bits du petit nombre
    sont silencieusement perdus dans l'arrondi.

    Args:
        tableau: Liste de flottants à additionner.

    Returns:
        Somme calculée naïvement (potentiellement biaisée).
    """
    somme = 0.0
    for x in tableau:
        somme += x
    return somme


def sommation_kahan(tableau: list) -> float:
    """Additionne les éléments d'un tableau avec l'algorithme de Kahan.

    La variable de compensation `c` capture les bits perdus à chaque arrondi
    et les réinjecte à l'itération suivante, réduisant l'erreur globale de
    O(n·ε) à O(ε) quel que soit la taille du tableau.

    Args:
        tableau: Liste de flottants à additionner.

    Returns:
        Somme calculée avec compensation d'erreurs (très proche de la valeur exacte).
    """
    somme = 0.0
    c = 0.0  # Accumulateur des petits arrondis perdus
    for x in tableau:
        # y absorbe l'erreur accumulée jusqu'ici
        y = x - c
        t = somme + y
        # (t - somme) annule la partie haute de y ; ce qui reste est l'erreur
        c = (t - somme) - y
        somme = t
    return somme


def exercice_61() -> None:
    """Exécute et affiche les résultats de l'exercice 6.1."""
    print("=" * 60)
    print("EXERCICE 6.1 — Sommation naïve vs Kahan")
    print("=" * 60)

    epsilon_machine = np.finfo(float).eps
    print(f"  Epsilon machine (ε) : {epsilon_machine:.2e}")

    # Un grand nombre suivi de 10 000 valeurs plus petites que ε/2
    # → la sommation naïve ne voit jamais ces petites valeurs
    valeurs = [1.0] + [epsilon_machine / 2.0] * 10_000

    somme_naive = sommation_naive(valeurs)
    somme_kahan = sommation_kahan(valeurs)
    valeur_exacte = 1.0 + 10_000 * (epsilon_machine / 2.0)

    print(f"  Somme naïve  : {somme_naive!r}")
    print(f"  Somme Kahan  : {somme_kahan!r}")
    print(f"  Valeur exacte: {valeur_exacte!r}")
    print(f"  Erreur naïve : {abs(somme_naive - valeur_exacte):.2e}")
    print(f"  Erreur Kahan : {abs(somme_kahan - valeur_exacte):.2e}")
    print()


# ===========================================================================
# Exercice 6.2 — Le Multiplicateur de Mensonge : sensibilité au conditionnement
# ===========================================================================

def exercice_62() -> None:
    """Exécute et affiche les résultats de l'exercice 6.2.

    Démontre qu'une perturbation de 1e-14 sur b peut provoquer une erreur
    relative massive sur la solution x lorsque κ(A) est grand.
    """
    print("=" * 60)
    print("EXERCICE 6.2 — Sensibilité au conditionnement (Matrice de Hilbert)")
    print("=" * 60)

    # Matrice de Hilbert 3×3 : exemple canonique de matrice mal conditionnée
    A = np.array([
        [1.0,       1.0 / 2.0, 1.0 / 3.0],
        [1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0],
        [1.0 / 3.0, 1.0 / 4.0, 1.0 / 5.0],
    ])
    b = np.array([1.0, 0.5, 0.3333])

    # 1. Conditionnement en norme 2
    kappa_A = np.linalg.cond(A, p=2)
    print(f"  Conditionnement κ(A) = {kappa_A:.4e}")

    # 2. Résolution du système exact — on utilise solve, jamais .inv()
    x_exact = np.linalg.solve(A, b)

    # 3. Perturbation microscopique sur b (ordre du bruit machine)
    b_perturbe = b.copy()
    b_perturbe[2] += 1e-14

    x_perturbe = np.linalg.solve(A, b_perturbe)

    # 4. Erreur relative induite sur la solution
    erreur_relative = np.linalg.norm(x_exact - x_perturbe) / np.linalg.norm(x_exact)

    print(f"  x exact   : {x_exact}")
    print(f"  x perturbé: {x_perturbe}")
    print(f"  Perturbation sur b        : 1e-14 (≈ bruit machine)")
    print(f"  Erreur relative sur x     : {erreur_relative:.6f}")
    print(f"  Borne théorique κ(A)·(δb/‖b‖) ≈ {kappa_A * 1e-14 / np.linalg.norm(b):.6f}")
    print()


# ===========================================================================
# Exercice 6.3 — Inversion Explicite vs Factorisation Directe
# ===========================================================================

def exercice_63() -> None:
    """Exécute et affiche les résultats de l'exercice 6.3.

    Compare l'inversion explicite A⁻¹b (mauvaise pratique) à np.linalg.solve
    (factorisation LU stable) sur un système dense 4000×4000.
    Mesure le temps CPU et la norme du résidu ‖Ax − b‖.
    """
    print("=" * 60)
    print("EXERCICE 6.3 — Inversion explicite vs Factorisation directe")
    print("=" * 60)

    n = 4000
    rng = np.random.RandomState(42)
    A = rng.rand(n, n)
    b = rng.rand(n)

    # --- Approche A : Mauvaise pratique (inversion explicite) ---
    t0 = time.time()
    # np.linalg.inv calcule A⁻¹ puis multiplie, soit 2×O(n³) flops
    x_inv = np.linalg.inv(A) @ b
    t_inv = time.time() - t0
    residu_inv = np.linalg.norm(A @ x_inv - b)

    # --- Approche B : Bonne pratique (factorisation LU stable) ---
    t0 = time.time()
    # np.linalg.solve utilise une factorisation LU avec pivotage partiel : O(n³) flops
    x_solve = np.linalg.solve(A, b)
    t_solve = time.time() - t0
    residu_solve = np.linalg.norm(A @ x_solve - b)

    ratio = t_inv / t_solve if t_solve > 0 else float("inf")

    print(f"  Inversion explicite → Temps : {t_inv:.4f}s | Résidu ‖Ax-b‖ : {residu_inv:.2e}")
    print(f"  Solveur direct      → Temps : {t_solve:.4f}s | Résidu ‖Ax-b‖ : {residu_solve:.2e}")
    print(f"  Ratio de gain (t_inv / t_solve) : {ratio:.2f}×")
    print()


# ===========================================================================
# Point d'entrée du module
# ===========================================================================

def run_all() -> None:
    """Lance les trois exercices de stabilité numérique en séquence."""
    print("\n" + "=" * 60)
    print("   PARTIE 6 — STABILITÉ NUMÉRIQUE (IEEE 754)")
    print("=" * 60 + "\n")
    exercice_61()
    exercice_62()
    exercice_63()


if __name__ == "__main__":
    run_all()
