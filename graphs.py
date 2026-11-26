import matplotlib.pyplot as plt


# строю только 3 нужных графика по данным тех же 24 проходов без повторных расчетов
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

    # график 2: ошибка гаусса от параметра eps, symlog нужен чтобы было видно и нули, и разные порядки
    plt.figure(figsize=(8, 5))
    for n in n_list:
        rows = sorted(by_n[n], key=lambda r: r["eps"])
        plt.plot(
            [r["eps"] for r in rows],
            [r["err_gauss"] for r in rows],
            "o-", label=f"n = {n}"
        )
    plt.xscale("log")
    plt.yscale("symlog", linthresh=1e-16)
    plt.title(r"График 2. Погрешность метода Гаусса от параметра $\varepsilon$")
    plt.xlabel(r"Параметр матрицы $\varepsilon$")
    plt.ylabel(r"$\|x_{\mathrm{Гаусс}} - x^*\|_\infty$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 3: число итераций метода зейделя, вывожу только реально достигнутые допуски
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

    fig.suptitle("График 3. Число итераций метода Зейделя (только достигнутые допуски)")
    plt.tight_layout()

    plt.show()