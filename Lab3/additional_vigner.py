import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from statsmodels.distributions.empirical_distribution import ECDF

# Определение полукруговой плотности Вигнера
x_vals = np.linspace(-1, 1, 1000)
f_x = (2 / np.pi) * np.sqrt(1 - x_vals**2)

# Численный расчёт функции распределения F(x)
F_x = np.cumsum(f_x)
F_x = F_x / F_x[-1]  # Нормировка до [0,1]

# Интерполяция обратной функции распределения
inverse_cdf = interp1d(F_x, x_vals, bounds_error=False, fill_value=(-1, 1))

# Генерация выборки через численную инверсию
size = 100000
u = np.random.rand(size)
samples = inverse_cdf(u)

# Визуализация

fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# Гистограмма + плотность
axs[0].hist(samples, bins=100, density=True, alpha=0.6, label='Сэмплы')
axs[0].plot(x_vals, f_x, 'r', lw=2, label='Теоретическая плотность')
axs[0].set_title('Плотность (Wigner semicircle)')
axs[0].legend()

# Функция распределения
ecdf = ECDF(samples)
axs[1].step(ecdf.x, ecdf.y, where='post', label='Эмпирическая функция', color='r', linestyle='--')
axs[1].set_title('Функция распределения')
axs[1].legend()

# Распределение точек на плоскости
axs[2].scatter(samples[1:], samples[:-1], alpha=0.3, s=5, label='(x, f(x)) точки')
axs[2].set_title('Распределение точек на плоскости')
axs[2].legend()

plt.tight_layout()
plt.savefig(f'graphics/Распределение Вигнера при {size}.png')
plt.show()
