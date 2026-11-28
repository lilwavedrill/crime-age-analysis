# Лабораторная работа 2.1. Выборочное наблюдение.

import math
import os
import random
from statistics import NormalDist

import matplotlib.pyplot as plt

# Папка со скриптом — файл с данными ищем рядом с ним, а не в текущем
# каталоге, иначе программа запускается только из своей папки.
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "Москва_2021.txt")

# Условие задачи
K_SAMPLES = 36      # сколько выборок формируем
GAMMA = 0.95        # надёжность оценки
DELTA = 3.0         # точность оценки математического ожидания, лет
STEP = 1            # длина интервала ряда выборочных средних, лет

# Аргумент функции Лапласа находим из условия Ф(t) = gamma / 2.
# Функция Лапласа связана с функцией нормального распределения как
# Ф(t) = F(t) - 0,5, поэтому F(t) = (1 + gamma) / 2, а t — это обратная
# функция нормального распределения, она есть в стандартной библиотеке.
T = NormalDist().inv_cdf((1 + GAMMA) / 2)

# Датчик случайных чисел фиксируем, чтобы отчёт воспроизводился
random.seed()


# Чтение исходных данных из файла
def load(filename):
    values = []
    with open(filename, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                values.append(int(line))
    return values


# Среднее арифметическое
def average(values):
    total = 0
    for v in values:
        total += v
    return total / len(values)


# Дисперсия
def variance(values, center):
    total = 0
    for v in values:
        total += (v - center) ** 2
    return total / len(values)


# Среднее квадратическое отклонение
def std_dev(values, center):
    return variance(values, center) ** 0.5


# Объём повторной выборки: n = t^2 * sigma^2 / delta^2, округляем вверх
def sample_size(sigma, t, delta):
    n = t * t * sigma * sigma / (delta * delta)
    return math.ceil(n)


# Одна выборка объёма size по схеме ПОВТОРНОГО отбора:
# значение берём случайно и возвращаем обратно, поэтому одно
# наблюдение может попасть в выборку несколько раз
def one_sample_mean(population, size):
    total = 0
    for i in range(size):
        total += random.choice(population)
    return total / size


# Интервальный ряд: левая граница — минимум вниз, правая — максимум вверх
def interval_series(values, step):
    low = math.floor(min(values))
    high = math.ceil(max(values))

    edges = []
    edge = low
    while edge <= high:
        edges.append(edge)
        edge += step

    counts = []
    for i in range(len(edges) - 1):
        counts.append(0)

    for v in values:
        i = int((v - low) // step)
        if i > len(counts) - 1:
            i = len(counts) - 1
        counts[i] += 1

    return edges, counts


data = load(DATA_FILE)

N = len(data)
mean = average(data)
sigma = std_dev(data, mean)

print("ЛАБОРАТОРНАЯ РАБОТА 2.1. ВЫБОРОЧНОЕ НАБЛЮДЕНИЕ")
print()
print("Генеральная совокупность:")
print("  Объём N            = %d" % N)
print("  Среднее M(X)       = %.4f" % mean)
print("  Дисперсия D(X)     = %.4f" % variance(data, mean))
print("  Ср. кв. откл. s    = %.4f" % sigma)


# 1. Объём выборки и выборочные средние
n = sample_size(sigma, T, DELTA)

print()
print("1. ОБЪЁМ ВЫБОРКИ И ВЫБОРОЧНЫЕ СРЕДНИЕ")
print("  Надёжность gamma   = %s" % GAMMA)
print("  Точность   delta   = %s года" % DELTA)
print("  Ф(t) = gamma / 2 = %s  ->  t = %.4f" % (GAMMA / 2, T))
print("  n = t^2 * s^2 / delta^2 = %.4f * %.4f / %.1f = %.4f"
      % (T ** 2, sigma ** 2, DELTA ** 2, T ** 2 * sigma ** 2 / DELTA ** 2))
print("  Округляем вверх:  n = %d" % n)
print()
print("  Выборочные средние %d выборок объёма %d:" % (K_SAMPLES, n))

means = []
for i in range(K_SAMPLES):
    means.append(one_sample_mean(data, n))

for i in range(K_SAMPLES):
    print("  %2d: %.4f" % (i + 1, means[i]), end="")
    if (i + 1) % 6 == 0:
        print()


# 2. Интервальный ряд, относительные частоты, гистограмма
edges, counts = interval_series(means, STEP)

print()
print("2. ИНТЕРВАЛЬНЫЙ РЯД И ГИСТОГРАММА")
print("  Минимальная средняя = %.4f  ->  левая граница  %d (вниз)"
      % (min(means), edges[0]))
print("  Максимальная средняя = %.4f  ->  правая граница %d (вверх)"
      % (max(means), edges[-1]))
print("  Длина интервала %d год,  интервалов %d" % (STEP, len(counts)))
print()
print("   N   интервал     n_i      w_i     w_i, %")
print("  " + "-" * 41)

summa_w = 0
for i in range(len(counts)):
    w = counts[i] / K_SAMPLES
    summa_w += w
    print("   %-3d %2d - %-5d %-6d  %.4f   %6.2f"
          % (i + 1, edges[i], edges[i + 1], counts[i], w, w * 100))

print("  " + "-" * 41)
print("   Итого         %-6d  %.4f   %6.2f" % (sum(counts), summa_w, summa_w * 100))

centers = []
shares = []
for i in range(len(counts)):
    centers.append((edges[i] + edges[i + 1]) / 2)
    shares.append(counts[i] / K_SAMPLES)

plt.figure(figsize=(10, 6))
plt.bar(centers, shares, width=STEP, edgecolor="black")
plt.xlabel("Выборочная средняя, лет")
plt.ylabel("Относительная частота w_i")
plt.title("Гистограмма относительных частот выборочных средних")
plt.xticks(edges)
plt.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "histogram.png"), dpi=150)
print()
print("  Гистограмма сохранена в файл histogram.png")

# Окно с графиком открываем последним, чтобы весь вывод был в консоли
plt.show()
