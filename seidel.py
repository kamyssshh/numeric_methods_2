import numpy as np


# метод зейделя, за один прогон запоминаю на какой итерации пробит каждый допуск по невязке ||Ax - b||_inf
def seidel_solve(A, b, tols=None, max_iter=25000, symmetrize=False):
    if tols is None:
        tols = [1e-8]

    # для плохой матрицы перехожу к A^T A x = A^T b, чтобы матрица стала симметричной и положит. определенной
    if symmetrize:
        M = A.T @ A
        rhs = A.T @ b
    else:
        M = A.astype(float)
        rhs = b.astype(float)

    n = len(b)
    x = np.zeros(n, dtype=float)
    min_tol = min(tols)
    reached = {t: None for t in tols}
    res = float(np.max(np.abs(A @ x - b)))

    for k in range(1, max_iter + 1):
        for i in range(n):
            # для j < i подставляю уже новые компоненты текущего шага, для j > i еще старые
            s1 = np.dot(M[i, :i], x[:i])
            s2 = np.dot(M[i, i + 1:], x[i + 1:])
            x[i] = (rhs[i] - s1 - s2) / M[i, i]

        res = float(np.max(np.abs(A @ x - b)))
        for t in tols:
            if reached[t] is None and res < t:
                reached[t] = k

        if res < min_tol:
            return x, k, res, reached

    return x, max_iter, res, reached