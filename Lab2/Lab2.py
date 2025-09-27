import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import scipy.stats as stats
from statsmodels.distributions.empirical_distribution import ECDF


# Генерация на основе центральной предельной теоремы
def generate_clt_normal(n: int, m: int, sigma: float) -> np.ndarray:
    r: np.ndarray = np.sum(np.random.uniform(0, 1, (12, n)), axis=0)
    y: np.ndarray = m + sigma * (r - 6)
    return np.ravel(y)


# Генерация на основе распределения Бокса-Мюллера
def generate_box_moller_normal(n: int, m: int, sigma: float) -> np.ndarray:
    r1: np.array = np.random.uniform(0, 1, n)
    r2: np.array = np.random.uniform(0, 1, n)
    if r1[0] > r2[0]:
        z0: np.ndarray = np.cos(2 * np.pi * r1) * np.sqrt(-2 * np.log(r2))  # Генерация z0
    else:
        z0: np.ndarray = np.sin(2 * np.pi * r1) * np.sqrt(-2 * np.log(r2))  # Генерация z1
    return m + sigma * np.ravel(z0)


# Генерация с помощью полярного метода Марсальи
def generate_marslya_polar_normal(n: int, m: int, sigma: float) -> np.ndarray:
    res: list = []
    while len(res) < n:
        x = np.random.uniform(-1, 1, 1)
        y = np.random.uniform(-1, 1, 1)
        s = x ** 2 + y ** 2
        if 0 < s < 1:
            z0 = (x / np.sqrt(s)) * np.sqrt(-2 * np.log(s))
            res.append(z0)
            z1 = (y / np.sqrt(s)) * np.sqrt(-2 * np.log(s))
            res.append(z1)
    return m + sigma * np.ravel(res)


# Генерация с помощью randn
def generate_randn_normal(n: int, m: int, sigma: float) -> np.ndarray:
    nxn = np.random.randn(1, n)
    return m + sigma * np.ravel(nxn[0])


# Визуализация распределения
def show_hist(m: int, sigma: int) -> None:
    for n in [1000, 5000, 10000]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

        axs[0, 0].hist(generate_randn_normal(n, m, sigma), bins=50, density=True, alpha=0.75, color='blue',
                       edgecolor='black')
        axs[0, 0].set_title('Функция randn')

        axs[0, 1].hist(generate_clt_normal(n, m, sigma), bins=50, density=True, alpha=0.75, color='green',
                       edgecolor='black')
        axs[0, 1].set_title('Центральная предельная теорема')

        axs[1, 0].hist(generate_box_moller_normal(n, m, sigma), bins=50, density=True, alpha=0.75, color='red',
                       edgecolor='black')
        axs[1, 0].set_title('Бокс-Мюллер')

        axs[1, 1].hist(generate_marslya_polar_normal(n, m, sigma), bins=50, density=True, alpha=0.75, color='purple',
                       edgecolor='black')
        axs[1, 1].set_title('Полярный метод Марсальи')

        for x in range(2):
            for y in range(2):
                axs[x, y].axvline(x=m + 3 * sigma, color='red', linestyle='--', linewidth=1.5, label=f'+3sigma')
                axs[x, y].axvline(x=m - 3 * sigma, color='red', linestyle='--', linewidth=1.5, label=f'-3sigma')

                axs[x, y].axvline(x=m + 2 * sigma, color='green', linestyle='--', linewidth=1.5, label=f'+2sigma')
                axs[x, y].axvline(x=m - 2 * sigma, color='green', linestyle='--', linewidth=1.5, label=f'-2sigma')

                axs[x, y].axvline(x=m + 1 * sigma, color='blue', linestyle='--', linewidth=1.5, label=f'+sigma')
                axs[x, y].axvline(x=m - 1 * sigma, color='blue', linestyle='--', linewidth=1.5, label=f'-sigma')

                axs[x, y].axvline(x=m, color='yellow', linestyle='--', linewidth=1.5, label=f'M[x]')

                axs[x, y].grid(True)
                axs[x, y].set_xlabel('Значение')
                axs[x, y].set_ylabel('Плотность')
                axs[x, y].legend(loc='upper right')

        fig.suptitle(f'Распределение для n={n}')

        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plt.savefig(f'figs/Плотность распределения для размера {n}.png')
        plt.show()


# Показ распределения на плоскости
def show_scatter(m: int, sigma: int) -> None:
    for n in [1000, 5000, 10000]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

        axs[0, 0].scatter(generate_randn_normal(n, m, sigma), generate_randn_normal(n, m, sigma), alpha=0.75,
                          color='blue', edgecolor='black')
        axs[0, 0].set_title('Функция randn')

        axs[0, 1].scatter(generate_clt_normal(n, m, sigma), generate_clt_normal(n, m, sigma), alpha=0.75, color='green',
                          edgecolor='black')
        axs[0, 1].set_title('Центральная предельная теорема')

        axs[1, 0].scatter(generate_box_moller_normal(n, m, sigma), generate_box_moller_normal(n, m, sigma), alpha=0.75,
                          color='red', edgecolor='black')
        axs[1, 0].set_title('Бокс-Мюллер')

        axs[1, 1].scatter(generate_marslya_polar_normal(n, m, sigma), generate_marslya_polar_normal(n, m, sigma),
                          alpha=0.75, color='purple', edgecolor='black')
        axs[1, 1].set_title('Полярный метод Марсальи')

        for x in range(2):
            for y in range(2):
                axs[x, y].grid(True)
                axs[x, y].set_xlabel('Значение')
                axs[x, y].set_ylabel('Плотность')

        fig.suptitle(f'Распределение на плоскости для n={n}')
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plt.savefig(f'figs/Распределение на плоскости для размера {n}.png')
        plt.show()


# Оценка метрик, полученных выборок
def estimate_distribution(m: int, sigma: int) -> None:
    for n in [1000, 5000, 10000]:
        print("_" * 10 + f"Центральная предельная теорема размера {n}" + "_" * 10)
        normal_generated: np.ndarray = generate_clt_normal(n, m, sigma)
        empirical_mean = np.mean(normal_generated)  # Мат. ожидание M[x]
        empirical_variance = np.var(normal_generated)  # Дисперсия D[x]
        empirical_std = np.std(normal_generated)  # Среднеквадратическое отклонение sigma
        print(f"Эмпирическое математическое ожидание: {empirical_mean}")
        print(f"Эмпирическая дисперсия: {empirical_variance}")
        print(f"Эмпирическое среднеквадратичное отклонение: {empirical_std}")

        print("_" * 10 + f"Распределение по преобразованию Бокса-Мюллера размера {n}" + "_" * 10)
        box_molller_generated: np.ndarray = generate_box_moller_normal(n, m, sigma)
        empirical_mean = np.mean(box_molller_generated)  # Мат. ожидание M[x]
        empirical_variance = np.var(box_molller_generated)  # Дисперсия D[x]
        empirical_std = np.std(box_molller_generated)  # Среднеквадратическое отклонение sigma
        print(f"Эмпирическое математическое ожидание: {empirical_mean}")
        print(f"Эмпирическая дисперсия: {empirical_variance}")
        print(f"Эмпирическое среднеквадратичное отклонение: {empirical_std}")

        print("_" * 10 + f"Распределение по полярному методу Марсальи размера {n}" + "_" * 10)
        marslya_polar_generated: np.ndarray = generate_marslya_polar_normal(n, m, sigma)
        empirical_mean = np.mean(marslya_polar_generated)  # Мат. ожидание M[x]
        empirical_variance = np.var(marslya_polar_generated)  # Дисперсия D[x]
        empirical_std = np.std(marslya_polar_generated)  # Среднеквадратическое отклонение sigma
        print(f"Эмпирическое математическое ожидание: {empirical_mean}")
        print(f"Эмпирическая дисперсия: {empirical_variance}")
        print(f"Эмпирическое среднеквадратичное отклонение: {empirical_std}")

        print("_" * 10 + f"Распределение с функцией randn размера {n}" + "_" * 10)
        randn_generated = generate_randn_normal(n, m, sigma)
        empirical_mean = np.mean(randn_generated)  # Мат. ожидание M[x]
        empirical_variance = np.var(randn_generated)  # Дисперсия D
        empirical_std = np.std(randn_generated)  # Среднеквадратическое отклонение sigma
        print(f"Эмпирическое математическое ожидание: {empirical_mean}")
        print(f"Эмпирическая дисперсия: {empirical_variance}")
        print(f"Эмпирическое среднеквадратичное отклонение: {empirical_std}")


# График теоретической плотности распределения и функции распределения
def plot_theoretical_pdf_cdf(m: float, sigma: float):
    x = np.linspace(m - 5 * sigma, m + 5 * sigma, 1000)
    pdf = norm.pdf(x, loc=m, scale=sigma)
    cdf = norm.cdf(x, loc=m, scale=sigma)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].plot(x, pdf, color='blue')
    axs[0].set_title('Плотность вероятности (PDF)')
    axs[0].grid(True)

    axs[1].plot(x, cdf, color='green')
    axs[1].set_title('Функция распределения (CDF)')
    axs[1].grid(True)

    fig.suptitle(f'Теоретическая плотность и функция распределения\nm = {m}, σ = {sigma}')
    plt.tight_layout()
    plt.savefig("figs/Пункт_4_PDF_CDF.png")
    plt.show()


# График эмпирической функции распределения
def show_ecdf(m: int, sigma: int) -> None:
    for n in [1000, 5000, 10000]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=True)

        data = generate_randn_normal(n, m, sigma)
        ecdf = ECDF(data)
        axs[0, 0].step(ecdf.x, ecdf.y, where="post", color="blue")
        axs[0, 0].set_title('Функция randn')

        data = generate_clt_normal(n, m, sigma)
        ecdf = ECDF(data)
        axs[0, 1].step(ecdf.x, ecdf.y, where="post", color="green")
        axs[0, 1].set_title('ЦПТ')

        data = generate_box_moller_normal(n, m, sigma)
        ecdf = ECDF(data)
        axs[1, 0].step(ecdf.x, ecdf.y, where="post", color="red")
        axs[1, 0].set_title('Бокс-Мюллер')

        data = generate_marslya_polar_normal(n, m, sigma)
        ecdf = ECDF(data)
        axs[1, 1].step(ecdf.x, ecdf.y, where="post", color="purple")
        axs[1, 1].set_title('Метод Марсальи')

        for x in range(2):
            for y in range(2):
                axs[x, y].grid(True)
                axs[x, y].set_xlabel('Значение')
                axs[x, y].set_ylabel('ECDF')

        fig.suptitle(f'Эмпирическая функция распределения при n={n}')
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plt.savefig(f'figs/ECDF_плотность_для_размера_{n}.png')
        plt.show()


# Показ графиков QQ
def show_qq(m: int, sigma: int) -> None:
    for n in [1000, 5000, 10000]:
        fig, axs = plt.subplots(2, 2, figsize=(12, 8))

        data = generate_randn_normal(n, m, sigma)
        stats.probplot(data, dist="norm", plot=axs[0, 0])
        axs[0, 0].set_title('Функция randn')

        data = generate_clt_normal(n, m, sigma)
        stats.probplot(data, dist="norm", plot=axs[0, 1])
        axs[0, 1].set_title('ЦПТ')

        data = generate_box_moller_normal(n, m, sigma)
        stats.probplot(data, dist="norm", plot=axs[1, 0])
        axs[1, 0].set_title('Бокс-Мюллер')

        data = generate_marslya_polar_normal(n, m, sigma)
        stats.probplot(data, dist="norm", plot=axs[1, 1])
        axs[1, 1].set_title('Метод Марсальи')

        for x in range(2):
            for y in range(2):
                axs[x, y].grid(True)

        fig.suptitle(f'QQ-графики при n={n}')
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        plt.savefig(f'figs/QQ_графики_для_размера_{n}.png')
        plt.show()


# Главная функция
def main() -> None:
    m: int = 17  # Математическое ожидание
    sigma: int = 1  # Среднеквадратичное отклонение

    show_hist(m, sigma)
    estimate_distribution(m, sigma)
    show_scatter(m, sigma)
    plot_theoretical_pdf_cdf(m, sigma)
    show_ecdf(m, sigma)
    show_qq(m=m, sigma=sigma)


if __name__ == "__main__":
    main()

