import numpy as np 

def gram_schmidt(X):
    n,p = X.shape
    Q = np.zeros((n,p))
    R = np.zeros((p,p))
    for j in range(p):
        v=X[:,j].copy()
        # Calcul of the next vect with the previous one 
        for i in range(j):
            R[i,j]=np.dot(Q[:,i],v)
            v=v-R[i,j]*Q[:,i]
        
        R[j,j]=np.linalg.norm(v)
        Q[:,j]=v/R[j,j]
    return Q, R


       

        