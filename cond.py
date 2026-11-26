import numpy as np
from gauss import gauss_solve


# бесконечная норма матрицы: максимум суммы модулей по строкам
def matrix_norm_inf(A):
    return float(np.max(np.sum(np.abs(A), axis=1)))


# обратная матрица через наш же метод гаусса (решаю n систем A * x = e_j)
def inverse_matrix(A):
    n = A.shape[0]
    inv = np.zeros((n, n), dtype=float)
    for j in range(n):
        e = np.zeros(n, dtype=float)
        e[j] = 1.0
        inv[:, j] = gauss_solve(A, e)
    return inv


# число обусловленности nu_inf(A) = ||A||_inf * ||A^-1||_inf
def cond_inf(A):
    A_inv = inverse_matrix(A)
    return matrix_norm_inf(A) * matrix_norm_inf(A_inv)