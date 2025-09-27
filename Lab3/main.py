import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF

# Параметры распределения
a = 50  # параметр формы
x_m = 1  # минимальное значение


# Функция генерации случайных чисел распределения Парето
def generate_pareto(N, a, x_m):
    gamma = np.random.uniform(0, 1, N)
    x = x_m * (1 - gamma) ** (-1 / a)
    return x


# Построение теоретической плотности распределения
def pareto_pdf(x, a, x_m):
    return (a * x_m ** a) / (x ** (a + 1))


# Построение теоретической функции распределения
def pareto_cdf(x, a, x_m):
    return 1 - (x_m / x) ** a


# Размеры выборок
sizes = [1000, 5000, 10000]

# Для сохранения результатов
results = []

for N in sizes:
    x = generate_pareto(N, a, x_m)

    # Оценки
    mean_x = np.mean(x)
    var_x = np.var(x)
    std_x = np.std(x)

    results.append((N, mean_x, var_x, std_x))

    # Гистограмма
    plt.figure()
    plt.hist(x, bins=50, density=True, alpha=0.6, color='skyblue', edgecolor='black')
    x_vals = np.linspace(x_m, np.max(x), 1000)
    plt.plot(x_vals, pareto_pdf(x_vals, a, x_m), 'r-', lw=2, label='Теоретическая плотность')
    plt.title(f'Гистограмма и теоретическая плотность (N={N})')
    plt.xlabel('x')
    plt.ylabel('Плотность')
    plt.legend()
    plt.grid()

    plt.xscale('log')

    plt.savefig(f"graphics/Гистограмма при {N}.png")
    plt.show()

    # Эмпирическая функция распределения
    ecdf = ECDF(x)
    plt.figure()
    plt.step(ecdf.x, ecdf.y, where='post', label='Эмпирическая функция')
    plt.plot(x_vals, pareto_cdf(x_vals, a, x_m), 'r-', lw=2, label='Теоретическая F(x)')
    plt.title(f'Эмпирическая и теоретическая функции распределения (N={N})')
    plt.xlabel('x')
    plt.ylabel('F(x)')
    plt.legend()
    plt.grid()

    plt.xscale('log')

    plt.savefig(f"graphics/Функция распределения при {N}.png")
    plt.show()

    # График "распределение на плоскости"
    plt.figure()
    plt.plot(x[:-1], x[1:], 'o', markersize=2)
    plt.title(f'Диаграмма рассеяния (N={N})')
    plt.xlabel('x[i]')
    plt.ylabel('x[i+1]')
    plt.grid()

    plt.xscale('log')

    plt.savefig(f"graphics/Диаграмма рассеяния при {N}.png")
    plt.show()

# Теоретические характеристики распределения Парето
theoretical_mean = (a * x_m) / (a - 1) if a > 1 else np.inf
theoretical_var = (a * x_m ** 2) / ((a - 1) ** 2 * (a - 2)) if a > 2 else np.inf
theoretical_std = np.sqrt(theoretical_var) if theoretical_var != np.inf else np.inf

results.append(("Теоретический", theoretical_mean, theoretical_var, theoretical_std))

df = pd.DataFrame(results, columns=['Размер выборки N', 'Среднее значение', 'Дисперсия', 'СКО'])
print(df)


# Смоделировать при метое обратной функции полукруговое распределение вигнера.

