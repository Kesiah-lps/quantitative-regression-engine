# Tests de gram_schmidt  —  lancer depuis la racine du projet :  pytest -v
import numpy as np
from src.linear_algebra.gram_schmidt import gram_schmidt

# Une matrice aléatoire fixe (seed 0) : 30 lignes, 5 colonnes
X = np.random.default_rng(0).normal(size=(30, 5))


def test_Q_est_orthonormee():
    Q, R = gram_schmidt(X)
    # colonnes de norme 1 et orthogonales entre elles  <=>  Q^T Q = I
    assert np.allclose(Q.T @ Q, np.eye(5))


def test_QR_redonne_X():
    Q, R = gram_schmidt(X)
    assert np.allclose(Q @ R, X)


def test_R_triangulaire_superieure():
    Q, R = gram_schmidt(X)
    # tout ce qui est sous la diagonale doit valoir 0
    assert np.allclose(np.tril(R, k=-1), 0)


def test_diagonale_de_R_positive():
    Q, R = gram_schmidt(X)
    assert np.all(np.diag(R) > 0)


def test_meme_resultat_que_numpy():
    Q, R = gram_schmidt(X)
    Q_np, R_np = np.linalg.qr(X)
    # numpy peut choisir des signes opposés : on les aligne avant de comparer
    signes = np.sign(np.diag(R_np))
    assert np.allclose(Q, Q_np * signes)
    assert np.allclose(R, R_np * signes[:, None])
