# quantitative-regression-engine

> *Linear regression rebuilt from scratch, from Gram-Schmidt and QR decomposition up to factor analysis of financial markets. Work in progress.*

## Pourquoi ce projet

Ce projet suit ma démarche d'apprentissage : **lire → coder → construire**.

En finance, la régression linéaire est partout : le bêta d'une action, les modèles factoriels, les ratios de couverture. On l'utilise souvent en une ligne de code, sans savoir comment elle est calculée. En lisant *Mathematics for Machine Learning*, j'ai voulu comprendre ce qu'il y a vraiment derrière. Je reconstruis donc chaque brique moi-même : l'orthogonalisation, la décomposition QR, puis la régression.

La question qui me guide :
**pourquoi une régression devient-elle instable quand les facteurs se ressemblent, et comment l'éviter ?**

La méthode « naïve » (les équations normales, `β = (XᵀX)⁻¹Xᵀy`) inverse une matrice qui peut être presque singulière. Quand les facteurs sont très corrélés, ce qui arrive souvent avec des données financières, les erreurs numériques explosent. Passer par la décomposition QR évite d'avoir à calculer cette inverse.

## Où j'en suis

| Étape | Notebook | Statut |
|---|---|---|
| 1. Gram-Schmidt | `01_gram_schmidt.ipynb` |  Fait (`src/linear_algebra/gram_schmidt.py`) |
| 2. Décomposition QR | `02_qr_decomposition.ipynb` |  vérifiée (`X = QR`, `QᵀQ = I`), comparée à `np.linalg.qr` |
| 3. Régression par QR | `03_linear_regression.ipynb` |  classe `LinearRegression` qui résout `Rβ = Qᵀy` |
| 4. Stabilité numérique | `04_numerical_stability.ipynb` | (soon) équations normales, QR et SVD face à des facteurs corrélés 
| 5. Données financières | `05_financial_data.ipynb` | (soon) bêta et régressions sur de vrais rendements |
| 6. ACP et facteurs | `06_pca_factor_analysis.ipynb` | (soon) retrouver les facteurs cachés d'un marché |

## Ce qui fonctionne déjà

La classe `LinearRegression` (`src/models/linear_regression.py`) :
- ajoute l'ordonnée à l'origine si on le demande ;
- vérifie les dimensions et le **rang** de la matrice de conception, et refuse un problème mal posé plutôt que de renvoyer un résultat faux ;
- résout `Rβ = Qᵀy` par substitution triangulaire ;
- calcule les prédictions, les résidus, ainsi que la MSE, la RMSE et le R².

```python
Q, R = np.linalg.qr(X_design, mode="reduced")
beta = solve_triangular(R, Q.T @ y)
```

Pour la valider, j'ai pris l'exemple simple du rendement d'un actif expliqué par celui du marché. La régression trouve **β = 1,99** et **R² ≈ 0,997**. J'ai aussi vérifié que les résidus sont bien **orthogonaux** aux colonnes de X (`Qᵀr ≈ 10⁻¹⁶`), ce qui est exactement la propriété géométrique des moindres carrés vue dans le livre.

## Organisation du code

```
src/
  linear_algebra/gram_schmidt.py   # orthogonalisation, codée à la main
  models/linear_regression.py      # régression par QR + métriques
notebooks/                         # les étapes, dans l'ordre
```

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (sur macOS / Linux : source .venv/bin/activate)
pip install numpy scipy matplotlib jupyter
jupyter notebook notebooks/
```

## Et ensuite

- **Terminer les notebooks 4 à 6.** L'objectif est fin janvier 2027.
- **Ajouter les tests unitaires** (`tests/test_qr.py`), comme pour mon moteur Monte Carlo.
- **L'ACP de l'étape 6** me servira dans mon projet de recherche à l'ENSC, pour mesurer à quel point des agents de trading se comportent « en troupeau ».
