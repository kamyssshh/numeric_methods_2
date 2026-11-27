import matplotlib.pyplot as plt

def build_graphs(results, eps_list, n_list, tol_list):
    by_eps = {eps: [r for r in results if r["eps"] == eps] for eps in eps_list}
    by_n = {n: [r for r in results if r["n"] == n] for n in n_list}

    # убираю 5 из подписей на оси x, чтобы 3 и 5 не слипались в "35"
    x_ticks = [n for n in n_list if n != 5]

    #график 1: зависимость числа обусловленности от размерности n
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
    plt.xticks(x_ticks)
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    #график 2: ошибка гаусса от параметра eps
    plt.figure(figsize=(8, 5))
    for n in n_list:
        rows = sorted(by_n[n], key=lambda r: r["eps"])
        xs = [r["eps"] for r in rows if r["err_gauss"] > 0]
        ys = [r["err_gauss"] for r in rows if r["err_gauss"] > 0]
        if xs:
            plt.loglog(xs, ys, "o-", label=f"n = {n}")
    plt.title(r"График 2. Погрешность метода Гаусса от параметра $\varepsilon$")
    plt.xlabel(r"Параметр матрицы $\varepsilon$")
    plt.ylabel(r"$\|x_{\mathrm{Гаусс}} - x^*\|_\infty$")
    plt.grid(True, which="both", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    #график 3: метод зейделя
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for eps in eps_list:
        rows = by_eps[eps]
        ax1.semilogy(
            [r["n"] for r in rows],
            [r["err_seidel"] for r in rows],
            "o-", label=rf"$\varepsilon = {eps:.0e}$"
        )
    ax1.set_title(r"Фактическая погрешность Зейделя (через $A^T A$)")
    ax1.set_xlabel("Размерность матрицы n")
    ax1.set_ylabel(r"$\|x_{\mathrm{Зейдель}} - x^*\|_\infty$")
    ax1.set_xticks(x_ticks)
    ax1.grid(True, which="both", alpha=0.5)
    ax1.legend()

    target_tol = 1e-6 if 1e-6 in tol_list else tol_list[0]
    styles = [
        ("o-", {"markersize": 9, "markerfacecolor": "none"}),
        ("s--", {"markersize": 7, "markerfacecolor": "none"}),
        ("^-.", {"markersize": 6, "markerfacecolor": "none"}),
        ("d:", {"markersize": 4}),
    ]
    for eps, (fmt, kwargs) in zip(eps_list, styles):
        rows = by_eps[eps]
        pts_n = [r["n"] for r in rows if r["reached"][target_tol] is not None]
        pts_k = [r["reached"][target_tol] for r in rows if r["reached"][target_tol] is not None]
        if pts_n:
            ax2.semilogy(pts_n, pts_k, fmt, label=rf"$\varepsilon = {eps:.0e}$", **kwargs)
    ax2.set_title(rf"Число итераций Зейделя (достигнутый допуск ${target_tol:.0e}$)")
    ax2.set_xlabel("Размерность матрицы n")
    ax2.set_ylabel("Число итераций")
    ax2.set_xticks(x_ticks)
    ax2.grid(True, which="both", alpha=0.5)
    ax2.legend()

    fig.suptitle("График 3. Исследование метода Зейделя")
    plt.tight_layout()

    plt.show()