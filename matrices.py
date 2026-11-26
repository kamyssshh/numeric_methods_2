import numpy as np


# метод гаусса с выбором главного элемента по столбцу
def gauss_solve(A, b):
    n = len(b)
    M = A.astype(float).copy()
    rhs = b.astype(float).copy()

    # прямой ход
    for k in range(n):
        # ищу максимум по модулю в текущем столбце ниже диагонали и меняю строки местами
        p = k + np.argmax(np.abs(M[k:, k]))
        if p != k:
            M[[k, p]] = M[[p, k]]
            rhs[[k, p]] = rhs[[p, k]]

        piv = M[k, k]
        M[k, k:] /= piv
        rhs[k] /= piv

        for i in range(k + 1, n):
            factor = M[i, k]
            M[i, k:] -= factor * M[k, k:]
            rhs[i] -= factor * rhs[k]

    # обратный ход снизу вверх
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = rhs[i] - np.dot(M[i, i + 1:], x[i + 1:])
    return x