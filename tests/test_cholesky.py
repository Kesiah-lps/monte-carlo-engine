# Tests de cholesky  —  lancer depuis la racine :  .venv\Scripts\python -m pytest -v
import numpy as np
import pytest
from src.linear_algebra.cholesky import cholesky

SIGMA = np.array([[0.04, 0.018],
                  [0.018, 0.09]])


def test_exemple_calcule_a_la_main():
    L = cholesky(SIGMA)
    assert np.allclose(L, [[0.2, 0.0], [0.09, np.sqrt(0.0819)]])


def test_reconstruction():
    L = cholesky(SIGMA)
    assert np.allclose(L @ L.T, SIGMA)


def test_meme_resultat_que_numpy():
    rng = np.random.default_rng(0)
    B = rng.normal(size=(5, 5))
    A = B @ B.T + 5 * np.eye(5)        # matrice définie positive au hasard
    assert np.allclose(cholesky(A), np.linalg.cholesky(A))


def test_refuse_une_matrice_impossible():
    mauvaise = np.array([[1.0, 0.9, -0.9],
                         [0.9, 1.0, 0.9],
                         [-0.9, 0.9, 1.0]])
    with pytest.raises(ValueError):
        cholesky(mauvaise)