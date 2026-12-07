import numpy as np
from src.linear_algebra.cholesky import cholesky


def simulate_returns(sigma_annuel, n_jours, seed=0):
    sigma_annuel = np.asarray(sigma_annuel, dtype=float)
    n_actifs = sigma_annuel.shape[0]            # nombre d'actions (lu sur la matrice)

    sigma_jour = sigma_annuel / 252             # 1) covariance d'UN jour
    L = cholesky(sigma_jour)                    # 2) la recette, à l'échelle du jour

    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n_jours, n_actifs))    # 3) pièces indépendantes N(0, 1)

    rendements = Z @ L.T                        # 4) recette appliquée à chaque jour
    return rendements