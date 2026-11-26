import matplotlib.pyplot as plt


# строю все 5 графиков строго по результатам тех же 24 проходов без повторных вычислений
def build_graphs(results, eps_list, n_list, tol_list):
    by_eps = {eps: [r for r in results if r["eps"] == eps] for eps in eps_list}

    # график 1: зависимость числа обусловленности от размерности
    plt.figure(figsize=(8, 5))
    for eps in eps_list:
        rows = by_eps[eps]
        plt.semilogy(
            [r["n"] for r in rows],
            [r["cond_inf"] for r in rows],
            'o-', label=rf'$\varepsilon = {eps:.0e}$'
        )
    plt.title(r'График 1. Число обусловленности $\nu_\infty(A)$ от размерности $n$')
    plt.xlabel('Размерность матрицы n')
    plt.ylabel(r'$\nu_\infty(A)$')
    plt.xticks(n_list)
    plt.grid(True, which='both', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 2: погрешность гаусса в линейной шкале (здесь видны все точки, включая нулевые ошибки)
    plt.figure(figsize=(8, 5))
    for eps in eps_list:
        rows = by_eps[eps]
        plt.plot(
            [r["n"] for r in rows],
            [r["err_gauss"] for r in rows],
            'o-', label=rf'$\varepsilon = {eps:.0e}$'
        )
    plt.title('График 2. Погрешность метода Гаусса (линейная шкала)')
    plt.xlabel('Размерность матрицы n')
    plt.ylabel(r'$\|x_{\mathrm{Гаусс}} - x^*\|_\infty$')
    plt.xticks(n_list)
    plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 3: погрешность зейделя через A^T A
    plt.figure(figsize=(8, 5))
    for eps in eps_list:
        rows = by_eps[eps]
        plt.semilogy(
            [r["n"] for r in rows],
            [r["err_seidel"] for r in rows],
            's--', label=rf'$\varepsilon = {eps:.0e}$'
        )
    plt.title(r'График 3. Погрешность метода Зейделя через $A^T A$')
    plt.xlabel('Размерность матрицы n')
    plt.ylabel(r'$\|x_{\mathrm{Зейдель}} - x^*\|_\infty$')
    plt.xticks(n_list)
    plt.grid(True, which='both', alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # график 4: сравнение ошибок гаусса и зейделя в лог. шкале (нулевые ошибки пропускаю из-за логарифма)
    plt.figure(figsize=(9, 5))
    colors = plt.cm.tab10(range(len(eps_list)))
    for eps, col in zip(eps_list, colors):
        rows = by_eps[eps]
        ns_g = [r["n"] for r in rows if r["err_gauss"] > 0]
        eg = [r["err_gauss"] for r in rows if r["err_gauss"] > 0]
        ns_s = [r["n"] for r in rows if r["err_seidel"] > 0]
        es = [r["err_seidel"] for r in rows if r["err_seidel"] > 0]

        if ns_g:
            plt.semilogy(ns_g, eg, 'o-', color=col, label=rf'Гаусс, $\varepsilon = {eps:.0e}$')
        if ns_s:
            plt.semilogy(ns_s, es, 's--', color=col, alpha=0.75, label=rf'Зейдель, $\varepsilon = {eps:.0e}$')

    plt.title('График 4. Сравнение погрешностей Гаусса и Зейделя (лог. шкала)')
    plt.xlabel('Размерность матрицы n')
    plt.ylabel(r'Погрешность $\|x - x^*\|_\infty$')
    plt.xticks(n_list)
    plt.grid(True, which='both', alpha=0.5)
    plt.legend(ncol=2, fontsize=9)
    plt.tight_layout()

    # график 5: число итераций зейделя, вывожу только те допуски, которые реально достигнуты до max_iter
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, eps in zip(axes.flat, eps_list):
        rows = by_eps[eps]
        for tol in tol_list:
            pts_n = [r["n"] for r in rows if r["reached"][tol] is not None]
            pts_k = [r["reached"][tol] for r in rows if r["reached"][tol] is not None]
            if pts_n:
                ax.semilogy(pts_n, pts_k, 'o-', markersize=5, label=rf'допуск ${tol:.0e}$')
        ax.set_title(rf'$\varepsilon = {eps:.0e}$')
        ax.set_xlabel('Размерность n')
        ax.set_ylabel('Число итераций')
        ax.set_xticks(n_list)
        ax.grid(True, which='both', alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle('График 5. Число итераций метода Зейделя (только достигнутые допуски)')
    plt.tight_layout()

    plt.show()