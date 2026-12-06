# Tests de LinearRegression  —  lancer depuis la racine du projet :  pytest -v
import numpy as np
import pytest
from src.models.linear_regression import LinearRegression

# Les 5 points du notebook 03
x = np.array([1, 2, 3, 4, 5], dtype=float)
X = x.reshape(-1, 1)
y = np.array([2.1, 3.9, 6.2, 7.8, 10.1])

# Données aléatoires plus grandes : 200 observations, 3 variables
rng = np.random.default_rng(123)
X_alea = rng.normal(size=(200, 3))
y_alea = 3.0 + X_alea @ np.array([1.5, -2.0, 0.5]) + rng.normal(scale=0.3, size=200)


# ---------- 1. Les coefficients sont justes ----------

def test_exemple_du_notebook():
    model = LinearRegression().fit(X, y)
    assert np.isclose(model.intercept_, 0.05)
    assert np.allclose(model.coef_, [1.99])


def test_retrouve_les_vrais_coefficients_sans_bruit():
    beta_vrai = np.array([2.0, -1.0, 3.5])
    y_parfait = -0.7 + X_alea @ beta_vrai          # aucune erreur
    model = LinearRegression().fit(X_alea, y_parfait)
    assert np.allclose(model.coef_, beta_vrai)
    assert np.isclose(model.intercept_, -0.7)


def test_meme_resultat_que_numpy():
    model = LinearRegression().fit(X_alea, y_alea)
    X_design = np.column_stack((np.ones(200), X_alea))
    beta_numpy = np.linalg.lstsq(X_design, y_alea, rcond=None)[0]
    assert np.allclose(np.r_[model.intercept_, model.coef_], beta_numpy)


def test_sans_intercept():
    model = LinearRegression(fit_intercept=False).fit(X_alea, y_alea)
    beta_numpy = np.linalg.lstsq(X_alea, y_alea, rcond=None)[0]
    assert model.intercept_ == 0.0
    assert np.allclose(model.coef_, beta_numpy)


# ---------- 2. Propriétés des résidus (phase A) ----------

def test_residus_orthogonaux_aux_colonnes():
    model = LinearRegression().fit(X_alea, y_alea)
    e = model.residuals(X_alea, y_alea)
    X_design = np.column_stack((np.ones(200), X_alea))
    assert np.allclose(X_design.T @ e, 0, atol=1e-9)


def test_somme_des_residus_nulle_avec_intercept():
    model = LinearRegression().fit(X_alea, y_alea)
    assert np.isclose(model.residuals(X_alea, y_alea).sum(), 0, atol=1e-9)


def test_somme_des_residus_non_nulle_sans_intercept():
    model = LinearRegression(fit_intercept=False).fit(X, y)
    assert abs(model.residuals(X, y).sum()) > 1e-3


# ---------- 3. Métriques ----------

def test_ajustement_parfait():
    y_droite = 4 - 2 * x
    model = LinearRegression().fit(X, y_droite)
    assert np.isclose(model.mean_squared_error(X, y_droite), 0)
    assert np.isclose(model.r2_score(X, y_droite), 1)


def test_rmse_est_la_racine_de_mse():
    model = LinearRegression().fit(X, y)
    assert np.isclose(model.root_mean_squared_error(X, y),
                      np.sqrt(model.mean_squared_error(X, y)))


# ---------- 4. Les erreurs sont bien levées ----------

def test_predict_avant_fit():
    with pytest.raises(ValueError):
        LinearRegression().predict(X)


def test_X_pas_en_2D():
    with pytest.raises(ValueError):
        LinearRegression().fit(x, y)                # x est 1D


def test_tailles_differentes():
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y[:4])


def test_valeur_manquante():
    y_nan = y.copy()
    y_nan[2] = np.nan
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y_nan)


def test_colonnes_colineaires():
    X_coli = np.column_stack((x, 2 * x))           # 2e colonne = 2 × la 1re
    with pytest.raises(ValueError):
        LinearRegression().fit(X_coli, y)


def test_pas_assez_d_observations():
    with pytest.raises(ValueError):
        LinearRegression().fit(np.ones((2, 3)), np.ones(2))


def test_r2_avec_y_constant():
    y_const = np.full(5, 3.0)
    model = LinearRegression().fit(X, y_const)
    with pytest.raises(ValueError):
        model.r2_score(X, y_const)
