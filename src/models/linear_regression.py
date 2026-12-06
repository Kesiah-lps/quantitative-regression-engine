
import numpy as np
from scipy.linalg import solve_triangular


class LinearRegression:

    def __init__(self, fit_intercept=True):
        self.fit_intercept = fit_intercept

        # Paramètres appris pendant fit()
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_features_in_ = None

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        # Vérification des dimensions
        if X.ndim != 2:
            raise ValueError("X doit être une matrice 2D.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X et y doivent avoir le même nombre de lignes.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X et y doivent contenir des valeurs finies.")

        self.n_features_in_ = X.shape[1]

        # Ajout de la constante si nécessaire
        if self.fit_intercept:
            X_design = np.column_stack((np.ones(X.shape[0]), X))
        else:
            X_design = X

        # Vérification du nombre d'observations
        if X_design.shape[0] < X_design.shape[1]:
            raise ValueError(
                "Il faut au moins autant d'observations que de paramètres."
            )

        # Décomposition QR
        Q, R = np.linalg.qr(X_design, mode="reduced")

        # Vérification du rang
        if np.linalg.matrix_rank(X_design) < X_design.shape[1]:
            raise ValueError("La matrice X est de rang insuffisant.")

        # Résolution de R beta = Q.T y
        qty = Q.T @ y
        beta = solve_triangular(R, qty)

        # Stockage des paramètres appris
        if self.fit_intercept:
            self.intercept_ = beta[0]
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = beta

        return self

    def predict(self, X):

        if self.coef_ is None:
            raise ValueError("Le modèle doit être entraîné avec fit() avant predict().")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X doit être une matrice 2D.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Le nombre de variables ne correspond pas au modèle.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X doit contenir des valeurs finies.")

        y_pred = X @ self.coef_ + self.intercept_

        return y_pred

    def residuals(self, X, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        y_pred = self.predict(X)

        if y.shape[0] != y_pred.shape[0]:
            raise ValueError("X et y doivent avoir le même nombre d'observations.")

        return y - y_pred

    def mean_squared_error(self, X, y):

        errors = self.residuals(X, y)
        
        return np.mean(errors ** 2)

    def root_mean_squared_error(self, X, y):

        return np.sqrt(self.mean_squared_error(X, y))

    def r2_score(self, X, y):

        y = np.asarray(y, dtype=float).reshape(-1)

        y_pred = self.predict(X)

        if y.shape[0] != y_pred.shape[0]:
            raise ValueError("X et y doivent avoir le même nombre d'observations.")

        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        if ss_tot == 0:
            raise ValueError("R² n'est pas défini lorsque y est constant.")

        return 1 - (ss_res / ss_tot)
