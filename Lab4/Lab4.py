import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pareto
from statsmodels.distributions.empirical_distribution import ECDF

# Параметры распределения Парето
alpha = 50  # shape
xm = 1  # scale
b = 1.2  # верхняя граница для метода исключения


# Теоретическая плотность
def f(x):
    return (alpha * xm ** alpha) / (x ** (alpha + 1))


# Теоретическая функция распределения
def F(x):
    return 1 - (xm / x) ** alpha


# Значения x для теоретических графиков
x_vals = np.linspace(xm, b, 1000)
max_f = f(x_vals).max()

# Размеры выборок
Ns = [1000, 5000, 10000]

# Результаты
results = []

for N in Ns:
    X = []
    total_attempts = 0
    while len(X) < N:
        x_rand = np.random.uniform(xm, b)
        y_rand = np.random.uniform(0, max_f)
        total_attempts += 1
        if y_rand <= f(x_rand):
            X.append(x_rand)
    X = np.array(X)

    # Статистика
    mean_val = X.mean()
    var_val = X.var()
    std_val = X.std()
    discarded = total_attempts - N

    # Сохраняем результаты
    results.append((N, mean_val, var_val, std_val, discarded))

    # График плотности и гистограмма
    plt.figure(figsize=(8, 6))
    plt.hist(X, bins=50, density=True, alpha=0.6, label='Гистограмма', color='skyblue', edgecolor='black')
    plt.plot(x_vals, f(x_vals), 'r', lw=2, label='Теоретическая плотность')
    plt.title(f'Гистограмма и теоретическая плотность, (N={N})')
    plt.xlabel('x')
    plt.xscale('log')
    plt.ylabel('Плотность')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'pictures/Гистограмма при {N}.png')
    plt.show()

    # Эмпирическая и теоретическая функция распределения
    ecdf = ECDF(X)
    plt.figure(figsize=(8, 6))
    plt.plot(ecdf.x, ecdf.y, label='Эмпирическая F(x)')
    plt.plot(x_vals, F(x_vals), label='Теоретическая F(x)')
    plt.title(f'Эмпирическая и теоретическая функции распределения (N={N})')
    plt.xlabel('x')
    plt.ylabel('F(x)')
    plt.grid(True)
    plt.legend()
    plt.xscale('log')
    plt.tight_layout()
    plt.savefig(f'pictures/Функция распределения при {N}.png')
    plt.show()

    # Диаграмма рассеяния
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:-1], X[1:], s=3, c=X[:-1], cmap='viridis')
    plt.title(f'Диаграмма рассеяния (N={N})')
    plt.xlabel('Индекс')
    plt.ylabel('Значение')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'pictures/Диаграмма рассеяния при {N}.png')
    plt.show()

# Теоретические значения
M_theor = (alpha * xm) / (alpha - 1)
D_theor = (alpha * xm ** 2) / ((alpha - 1) ** 2 * (alpha - 2))
S_theor = np.sqrt(D_theor)

# Таблица результатов
print(f"{'N':>6} | {'M[x]':>7} | {'D[x]':>7} | {'σ':>7} | {'Отброшено':>10}")
print("-" * 50)
for N, M, D, S, K in results:
    print(f"{N:6} | {M:7.4f} | {D:7.4f} | {S:7.4f} | {K:10}")

print("\nТеоретические значения:")
print(f"Мат. ожидание: {M_theor:.4f}")
print(f"Дисперсия:     {D_theor:.4f}")
print(f"СКО:           {S_theor:.4f}")
