import math
import matplotlib.pyplot as plt


# строю все 5 графиков строго из данных тех же 24 проходов без повторных расчетов
def build_graphs(results, eps_list, n_list, tol_list):
    by_eps = {eps: [r for r in results if r["eps"] == eps] for eps in eps_list}
    by_n = {n: [r for r in results if r["n"] == n] for n in n_list}

    # график 1: зависимость числа обусловленности от размерности n
    plt.figure(figsize=(8, 5))
    for eps in eps_list:
        rows = by_eps[eps]
        plt.semilogy(
            [r["n"] for r in rows],
            [r["cond_inf"] for r in rows],
            "o-", label=rf"$\varepsilon = {eps:.0e}$"
        )
    plt.title(r"График 1. Число обусловленности $\nu_\infty(A)$ от размерности $n$")
    plt.xlabel("Размерность матрицы n")
    plt.ylabel(r"$\nu_\infty(A)$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 2: погрешность гаусса, symlog показывает и нулевые ошибки, и разные порядки
    plt.figure(figsize=(8, 5))
    for eps in eps_list:
        rows = by_eps[eps]
        plt.plot(
            [r["n"] for r in rows],
            [r["err_gauss"] for r in rows],
            "o-", label=rf"$\varepsilon = {eps:.0e}$"
        )
    plt.yscale("symlog", linthresh=1e-16)
    plt.title("График 2. Фактическая погрешность метода Гаусса (symlog)")
    plt.xlabel("Размерность матрицы n")
    plt.ylabel(r"$\|x_{\mathrm{Гаусс}} - x^*\|_\infty$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 3: как число обусловленности зависит от параметра eps при фиксированном n
    plt.figure(figsize=(8, 5))
    for n in n_list:
        rows = sorted(by_n[n], key=lambda r: r["eps"])
        plt.loglog(
            [r["eps"] for r in rows],
            [r["cond_inf"] for r in rows],
            "o-", label=f"n = {n}"
        )
    plt.title(r"График 3. Число обусловленности $\nu_\infty(A)$ от параметра $\varepsilon$")
    plt.xlabel(r"Параметр матрицы $\varepsilon$")
    plt.ylabel(r"$\nu_\infty(A)$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 4: погрешность гаусса от числа обусловленности (нулевые ошибки пропускаю из-за лог. шкалы)
    plt.figure(figsize=(8, 5))
    zeros = 0
    for eps in eps_list:
        rows = by_eps[eps]
        zeros += sum(1 for r in rows if r["err_gauss"] == 0)
        pts = [r for r in rows if r["err_gauss"] > 0 and math.isfinite(r["cond_inf"])]
        if pts:
            plt.scatter(
                [r["cond_inf"] for r in pts],
                [r["err_gauss"] for r in pts],
                label=rf"$\varepsilon = {eps:.0e}$"
            )
    plt.xscale("log")
    plt.yscale("log")
    plt.title(r"График 4. Погрешность Гаусса в зависимости от $\nu_\infty(A)$")
    plt.xlabel(r"Число обусловленности $\nu_\infty(A)$")
    plt.ylabel(r"$\|x_{\mathrm{Гаусс}} - x^*\|_\infty$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    if zeros > 0:
        plt.figtext(0.12, 0.01, f"Нулевые ошибки ({zeros}) опущены из-за логарифмической шкалы.", fontsize=8)
    plt.tight_layout()

    # график 5: число итераций зейделя, вывожу только реально достигнутые допуски
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, eps in zip(axes.flat, eps_list):
        rows = by_eps[eps]
        for tol in tol_list:
            pts_n = [r["n"] for r in rows if r["reached"][tol] is not None]
            pts_k = [r["reached"][tol] for r in rows if r["reached"][tol] is not None]
            if pts_n:
                ax.semilogy(pts_n, pts_k, "o-", markersize=5, label=rf"допуск ${tol:.0e}$")
        ax.set_title(rf"$\varepsilon = {eps:.0e}$")
        ax.set_xlabel("Размерность n")
        ax.set_ylabel("Число итераций")
        ax.grid(True, which="both", alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle("График 5. Число итераций метода Зейделя (только достигнутые допуски)")
    plt.tight_layout()

    plt.show()