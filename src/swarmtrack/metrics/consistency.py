import numpy as np


def nees(x_true, x_est, P):
    e = x_true - x_est
    return float(e @ np.linalg.solve(P, e))

def nis(y, S):
    return float(y @ np.linalg.solve(S, y))
    
