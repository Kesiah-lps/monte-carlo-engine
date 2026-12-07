import numpy as np


def cholesky(A):
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))

    for j in range(n):
        # 1) Diagonale : racine de A[j, j] moins les carrés déjà placés sur la ligne j
        s = A[j, j] - np.dot(L[j, :j], L[j, :j])
        if s <= 0:
            raise ValueError("La matrice n'est pas définie positive.")
        
        L[j, j] = np.sqrt(s)

        # 2) Sous la diagonale : ce qu'il reste de A[i, j], divisé par L[j, j]
        for i in range(j + 1, n):
            L[i, j] = (A[i, j] - np.dot(L[i, :j], L[j, :j])) / L[j, j]

    return L