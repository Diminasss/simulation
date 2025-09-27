import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy import stats

# Чтение и подготовка данных
df_part_2: pd.DataFrame = pd.read_csv("part_2.csv")
df_part_2: pd.DataFrame = (
    pd.DataFrame(df_part_2['variant_4'])
    .sort_values('variant_4')
    .reset_index(drop=True)
    .rename(columns={'variant_4': 'data'})
)

# Количество данных
N: int = len(df_part_2)
print("Количество", N)

# Математическое ожидание
M_x: float = df_part_2['data'].mean()
print("M[x] (мат. ожидание)", M_x)

# Размах
r: float = df_part_2['data'].max() - df_part_2['data'].min()
print("Размах", r)

# Количество интервалов по Стёрджессу
k: int = math.ceil(1 + 3.322 * np.log10(N))
print("Количество интервалов", k)

# Размер интервалов
h: float = r / k
print("Размер промежутков", h)

# D[x] дисперсия
D_x: float = np.var(df_part_2['data'].values)
print("D[x] (дисперсия)", D_x)

# sigma (СКО)
sigma: float = math.sqrt(D_x)
print("sigma (СКО)", sigma)

# Мода
mode: float = float(stats.mode(df_part_2['data'].values)[0])  # Возвращает массив, берём первое значение
print("Мода", mode)

# Медиана
median = np.median(df_part_2['data'].values)
print("Медиана", median)

# Коэффициент асимметрии
skew = stats.skew(df_part_2['data'].values)
print("Коэффициент асимметрии", skew)

# Эксцесс
kurtosis = stats.kurtosis(df_part_2['data'].values)
print("Эксцесс", kurtosis)


# Формирование интервалов с помощью pd.cut
bins = np.linspace(df_part_2['data'].min(), df_part_2['data'].max(), k + 1)
df_part_2['interval'] = pd.cut(df_part_2['data'], bins=bins, include_lowest=True, right=True)

# Подсчёт количества элементов в каждом интервале
interval_counts = df_part_2['interval'].value_counts().sort_index()

# Формирование DataFrame с интервалами, количеством и кумулятивной суммой
intervals_df = pd.DataFrame({
    'start': [interval.left for interval in interval_counts.index],
    'end': [interval.right for interval in interval_counts.index],
    'count': interval_counts.values,
    'cumulative': interval_counts.cumsum().values
})

print("\nИнтервалы")
print(intervals_df)
print(df_part_2)

plt.figure(figsize=(8, 4))
plt.hist(df_part_2['data'], bins=bins, edgecolor='black', alpha=0.7)
plt.title("Гистограмма распределения данных")
plt.xlabel("Значения данных")
plt.ylabel("Частота")
plt.grid(True)
plt.tight_layout()
plt.savefig("diagrams/hist.png")
plt.show()



# Вычисляем середины интервалов
intervals_df['midpoint'] = (intervals_df['start'] + intervals_df['end']) / 2

# Строим полигон частот
plt.figure(figsize=(8, 4))
plt.plot(intervals_df['midpoint'], intervals_df['count'], marker='o', linestyle='-', color='blue')
plt.title("Полигон частот")
plt.xlabel("Значения (середины интервалов)")
plt.ylabel("Частота")
plt.grid(True)
plt.tight_layout()
plt.savefig("diagrams/intervals.png")
plt.show()


# Строим эмпирическую функцию распределения (ЭФР)
plt.figure(figsize=(8, 4))

# Нормализуем кумулятивные частоты для ЭФР
efr = intervals_df['cumulative'] / interval_counts.sum()

# Строим ЭФР
plt.plot(intervals_df['midpoint'], efr,  color='green', linestyle='-', linewidth=2)

plt.title("Эмпирическая функция распределения (ЭФР)")
plt.xlabel("Значения данных (середины интервалов)")
plt.ylabel("Эмпирическая вероятность")
plt.grid(True)
plt.tight_layout()
plt.savefig("diagrams/efr.png")
plt.show()
