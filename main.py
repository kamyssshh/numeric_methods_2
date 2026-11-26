import csv
import numpy as np

from matrices import make_good, make_bad
from gauss import gauss_solve
from seidel import seidel_solve
from cond import cond_inf
from graphs import build_graphs

# 6 размерностей x 4 значения eps = 24 системы
N_LIST = [3, 4, 5, 6, 7, 8]
EPS_LIST = [1e-3, 1e-4, 1e-5, 1e-6]
TOL_LIST = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
MAX_ITER = 25000


def save_csv(results, tol_list, path="results.csv"):
    headers = [
        "n", "eps", "cond_inf",
        "err_gauss", "res_gauss",
        "err_seidel", "res_seidel", "iters_seidel"
    ] + [f"iters_tol_{t:.0e}" for t in tol_list]

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)
        for r in results:
            row = [
                r["n"],
                f"{r['eps']:.0e}",
                f"{r['cond_inf']:.6f}",
                f"{r['err_gauss']:.6e}",
                f"{r['res_gauss']:.6e}",
                f"{r['err_seidel']:.6e}",
                f"{r['res_seidel']:.6e}",
                r["iters_seidel"],
            ] + [
                "" if r["reached"][t] is None else r["reached"][t]
                for t in tol_list
            ]
            writer.writerow(row)


def main():
    # сначала проверяю оба метода на хорошо обусловленной СЛАУ при N=3
    A_g, b_g, xt_g = make_good()
    c_g = cond_inf(A_g)
    xg = gauss_solve(A_g, b_g)
    xs, ks, res_s, _ = seidel_solve(A_g, b_g, tols=[1e-8], symmetrize=False)

    print("=== Проверочная хорошо обусловленная СЛАУ (N = 3) ===")
    print(f"nu_inf(A) = {c_g:.4f}")
    print(f"Точный ответ: {xt_g}")
    print(f"Гаусс:   x = {np.round(xg, 10)}, ошибка = {np.max(np.abs(xg - xt_g)):.2e}")
    print(f"Зейдель: x = {np.round(xs, 10)}, ошибка = {np.max(np.abs(xs - xt_g)):.2e}, итераций = {ks}, невязка = {res_s:.2e}")

    # 24 прогона по плохо обусловленной системе
    results = []
    print("\n=== Плохо обусловленная СЛАУ (24 системы) ===")
    print(f"{'eps':^7} | {'n':^3} | {'nu_inf(A)':^11} | {'Ош. Гаусса':^11} | {'Ош. Зейделя':^11} | {'Итераций':^9}")
    print("-" * 66)

    for eps in EPS_LIST:
        for n in N_LIST:
            A, b, xt = make_bad(n, eps)
            c_val = cond_inf(A)

            xg = gauss_solve(A, b)
            err_g = float(np.max(np.abs(xg - xt)))
            res_g = float(np.max(np.abs(A @ xg - b)))

            xs, ks, res_s, reached = seidel_solve(
                A, b, tols=TOL_LIST, max_iter=MAX_ITER, symmetrize=True
            )
            err_s = float(np.max(np.abs(xs - xt)))

            results.append({
                "n": n,
                "eps": eps,
                "cond_inf": c_val,
                "err_gauss": err_g,
                "res_gauss": res_g,
                "err_seidel": err_s,
                "res_seidel": res_s,
                "iters_seidel": ks,
                "reached": reached,
            })

            print(f"{eps:^7.0e} | {n:^3d} | {c_val:^11.2f} | {err_g:^11.2e} | {err_s:^11.2e} | {ks:^9d}")

    save_csv(results, TOL_LIST)
    print("\nТаблица сохранена в results.csv")

    build_graphs(results, EPS_LIST, N_LIST, TOL_LIST)


if __name__ == "__main__":
    main()