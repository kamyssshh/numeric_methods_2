import numpy as np


# метод зейделя, за один прогон ловлю на какой итерации пробит каждый допуск (сразу по шагу и по невязке)
def seidel_solve(A, b, tols=None, max_iter=2000, symmetrize=False):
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
    diag = np.diag(M)
    res = float(np.max(np.abs(A @ x - b)))
    status = "лимит итераций"

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            # считаю сумму по всей строке кроме диагонали, внутри x уже лежат новые компоненты для j < i
            s = np.dot(M[i], x) - diag[i] * x[i]
            x[i] = (rhs[i] - s) / diag[i]

        # страховка на случай переполнения
        if not np.all(np.isfinite(x)):
            status = "переполнение"
            return x, k, float("nan"), reached, status

        diff = float(np.max(np.abs(x - x_old)))
        res = float(np.max(np.abs(A @ x - b)))

        # двойной критерий: и шаг между итерациями, и невязка должны быть <= допуска
        for t in tols:
            if reached[t] is None and diff <= t and res <= t:
                reached[t] = k

        if diff <= min_tol and res <= min_tol:
            status = "все допуски достигнуты"
            return x, k, res, reached, status

        # страховка если вдруг приближения улетели в космос
        if np.max(np.abs(x)) > 1e15:
            status = "сильный рост приближений"
            return x, k, res, reached, status

    return x, max_iter, res, reached, status