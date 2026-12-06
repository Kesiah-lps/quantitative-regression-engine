import numpy as np 
from scipy.linalg import solve_triangular

def solve_normal_equations(X,y):

    beta= np.linalg.solve(X.T@X,X.T@y)

    return beta

def solve_qr(X,y):

    Q,R=np.linalg.qr(X)
    qty=Q.T@y
    beta = solve_triangular(R, qty)

    return beta

def solve_svd(X, y):

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    uty = U.T @ y          # 1) projeter y sur les u_i
    z = uty / S            # 2) diviser chaque composante par sigma_i
    beta = Vt.T @ z        # 3) recombiner avec les v_i  (Vt.T = V)

    return beta