import numpy as np

N = 3


# проверочная хорошо обусловленная матрица для N=3, точный ответ (1, 1, 1)
def make_good():
    A = np.array([
        [N + 2, 1, 1],
        [1, N + 4, 1],
        [1, 1, N + 6]
    ], dtype=float)
    b = np.array([N + 4, N + 6, N + 8], dtype=float)
    x_true = np.ones(3, dtype=float)
    return A, b, x_true


# плохо обусловленная матрица A0 + eps*N*A1 размерности n
def make_bad(n, eps):
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                A[i, j] = 1.0 + eps * N
            elif i < j:
                A[i, j] = -(1.0 + eps * N)
            else:
                A[i, j] = eps * N

    b = np.full(n, -1.0, dtype=float)
    b[-1] = 1.0

    # последний столбец матрицы равен (1 + eps*N) * b, поэтому точный ответ такой
    x_true = np.zeros(n, dtype=float)
    x_true[-1] = 1.0 / (1.0 + eps * N)
    return A, b, x_true