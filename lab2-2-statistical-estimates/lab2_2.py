# Лабораторная работа 2.2. Статистические оценки параметров распределения.

import math
import os
import random

import matplotlib.pyplot as plt

# Папка со скриптом — файл с данными ищем рядом с ним, а не в текущем
# каталоге, иначе программа запускается только из своей папки.
FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "Москва_2021.txt")

# Условие задачи (те же параметры, что в лабораторной 2.1)
K_SAMPLES = 1000      # сколько выборок формируем
GAMMA = 0.95        # надёжность оценки
DELTA = 3.0         # точность оценки математического ожидания, лет
STEP = 1            # длина интервала ряда выборочных средних, лет

# Аргумент функции Лапласа для надёжности 0,95:
# по условию Ф(t) = gamma / 2 = 0,475, по таблице этому отвечает t = 1,96
T = 1.96

# Таблица распределения Стьюдента: t(gamma, k) для надёжности 0,95,
# k — число степеней свободы. Значения взяты из таблицы в учебнике.
# Для k, которых в таблице нет, значение находим линейной интерполяцией
# между двумя соседними строками.
STUDENT_095 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984,
    120: 1.980,
}

# Датчик случайных чисел не фиксируем: при каждом запуске
# формируются новые выборки, как и должно быть при случайном отборе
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


# Исправленная дисперсия: сумма квадратов отклонений делится на n - 1,
# а не на n. Деление на n даёт смещённую оценку генеральной дисперсии
# (её математическое ожидание равно (n-1)/n * D), поэтому выборочную
# дисперсию поправляют множителем n / (n - 1) — поправкой Бесселя.
def corrected_variance(values, center):
    total = 0
    for v in values:
        total += (v - center) ** 2
    return total / (len(values) - 1)


# Исправленное среднее квадратическое отклонение s
def corrected_std(values, center):
    return corrected_variance(values, center) ** 0.5


# Объём повторной выборки: n = t^2 * sigma^2 / delta^2, округляем вверх
def sample_size(sigma, t, delta):
    n = t * t * sigma * sigma / (delta * delta)
    return math.ceil(n)


# Одна выборка объёма size по схеме ПОВТОРНОГО отбора:
# значение берём случайно и возвращаем обратно, поэтому одно
# наблюдение может попасть в выборку несколько раз
def one_sample(population, size):
    sample = []
    for i in range(size):
        sample.append(random.choice(population))
    return sample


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


# Средняя взвешенная интервального ряда: вместо самих значений
# берутся середины интервалов, каждая с весом своей частоты
def weighted_average(centers, counts):
    total = 0
    for i in range(len(centers)):
        total += centers[i] * counts[i]
    return total / sum(counts)


# Среднее квадратическое отклонение интервального ряда
def weighted_std(centers, counts, center):
    total = 0
    for i in range(len(centers)):
        total += (centers[i] - center) ** 2 * counts[i]
    return (total / sum(counts)) ** 0.5


# Плотность стандартного нормального распределения
# fi(u) = 1 / sqrt(2*pi) * e^(-u^2 / 2)
def fi(u):
    return math.exp(-u * u / 2) / math.sqrt(2 * math.pi)


# Квантиль распределения Стьюдента по таблице.
# Если нужного k в таблице нет, берём два ближайших и считаем
# промежуточное значение линейной интерполяцией
def student(k):
    if k in STUDENT_095:
        return STUDENT_095[k]

    keys = sorted(STUDENT_095)
    if k < keys[0]:
        return STUDENT_095[keys[0]]
    if k > keys[-1]:
        return T                      # при больших k таблица сходится к 1,96

    left = keys[0]
    right = keys[-1]
    for key in keys:
        if key < k:
            left = key
        if key > k:
            right = key
            break

    t_left = STUDENT_095[left]
    t_right = STUDENT_095[right]
    return t_left + (t_right - t_left) * (k - left) / (right - left)


data = load(DATA_FILE)

N = len(data)
mean = average(data)
sigma = std_dev(data, mean)

print("ЛАБОРАТОРНАЯ РАБОТА 2.2.")
print("СТАТИСТИЧЕСКИЕ ОЦЕНКИ ПАРАМЕТРОВ РАСПРЕДЕЛЕНИЯ")
print()
print("Генеральная совокупность:")
print("  Объём N            = %d" % N)
print("  Среднее M(X)       = %.4f" % mean)
print("  Дисперсия D(X)     = %.4f" % variance(data, mean))
print("  Ср. кв. откл. s    = %.4f" % sigma)


# Формируем выборки так же, как в лабораторной 2.1
n = sample_size(sigma, T, DELTA)

samples = []
means = []
for i in range(K_SAMPLES):
    sample = one_sample(data, n)
    samples.append(sample)
    means.append(average(sample))

print()
print("Объём одной выборки  n = t^2 * s^2 / delta^2 = %d" % n)
print("Число выборок        K = %d" % K_SAMPLES)


# 1. Выравнивание статистического ряда по нормальному закону
edges, counts = interval_series(means, STEP)

centers = []
for i in range(len(counts)):
    centers.append((edges[i] + edges[i + 1]) / 2)

# Точечные оценки параметров методом моментов: приравниваем
# теоретические начальный и центральный моменты их выборочным
# значениям. Для нормального закона это даёт a = выборочная средняя,
# sigma = выборочное среднее квадратическое отклонение.
a_est = weighted_average(centers, counts)
sigma_est = weighted_std(centers, counts, a_est)

print()
print("1. ВЫРАВНИВАНИЕ СТАТИСТИЧЕСКОГО РЯДА ПО НОРМАЛЬНОМУ ЗАКОНУ")
print()
print("  Интервальный ряд выборочных средних:")
print("  длина интервала %d год, интервалов %d" % (STEP, len(counts)))
print()
print("  Точечные оценки параметров (метод моментов):")
print("    a      = %.4f" % a_est)
print("    sigma  = %.4f" % sigma_est)
print()
print("  Теоретические частоты: n' = N * h / sigma * fi(u),")
print("  где u = (x - a) / sigma,  N = %d,  h = %d" % (K_SAMPLES, STEP))
print()
print("   N   интервал       x_i      n_i       u_i     fi(u_i)     n'_i")
print("  " + "-" * 62)

theory = []
for i in range(len(counts)):
    u = (centers[i] - a_est) / sigma_est
    f_u = fi(u)
    n_theory = K_SAMPLES * STEP / sigma_est * f_u
    theory.append(n_theory)
    print("   %-3d %2d - %-6d %6.2f %6d %9.4f %10.4f %9.4f"
          % (i + 1, edges[i], edges[i + 1], centers[i],
             counts[i], u, f_u, n_theory))

print("  " + "-" * 62)
print("   Итого                  %6d                      %9.4f"
      % (sum(counts), sum(theory)))
print()
print("  Сумма теоретических частот близка к объёму совокупности %d,"
      % K_SAMPLES)
print("  значит выравнивание выполнено верно.")
print()
print("  График строится в шкале относительных частот: по оси Y отложена")
print("  частость w_i = n_i / N, кривая Гаусса — плотность f(x) = fi(u)/sigma.")
print("  При h = %d год произведение f(x) * h численно равно частости," % STEP)
print("  поэтому столбцы и кривая сопоставимы напрямую.")


# График строим в шкале относительных частот: по оси Y откладываем
# частость w_i = n_i / N, а кривую Гаусса — как плотность нормального
# распределения f(x) = fi(u) / sigma. При длине интервала h = 1 год
# произведение f(x) * h численно равно частости, поэтому столбцы и
# кривая оказываются в одном масштабе и их можно сравнивать напрямую.
chastosti = []
for i in range(len(counts)):
    chastosti.append(counts[i] / K_SAMPLES)

plt.figure(figsize=(10, 6))
plt.bar(centers, chastosti, width=STEP, edgecolor="black",
        color="#5b8db8", label="частость w_i")

# Кривую строим по мелкому шагу, чтобы линия была плавной
krivaya_x = []
krivaya_y = []
x = edges[0]
while x <= edges[-1]:
    u = (x - a_est) / sigma_est
    krivaya_x.append(x)
    krivaya_y.append(fi(u) / sigma_est)
    x += 0.05

plt.plot(krivaya_x, krivaya_y, color="#c0392b", linewidth=2,
         label="кривая Гаусса f(x) = fi(u) / sigma")
plt.xlabel("Выборочная средняя, лет")
plt.ylabel("Частость w_i  и  плотность f(x)")
plt.title("Выравнивание статистического ряда по нормальному закону")
plt.xticks(edges)
plt.grid(True, axis="y", linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "кривая_гаусса.png"), dpi=150)
print()
print("  График сохранён в файл кривая_гаусса.png")


# 2. Доверительный интервал для математического ожидания
# Среднее квадратическое отклонение генеральной совокупности считаем
# неизвестным, поэтому вместо функции Лапласа используем распределение
# Стьюдента с k = n - 1 степенями свободы.
vyborka = samples[0]

x_sredn = average(vyborka)
s = corrected_std(vyborka, x_sredn)
k = len(vyborka) - 1
t_gamma = student(k)
tochnost = t_gamma * s / math.sqrt(len(vyborka))

print()
print("2. ДОВЕРИТЕЛЬНЫЙ ИНТЕРВАЛ ДЛЯ МАТЕМАТИЧЕСКОГО ОЖИДАНИЯ")
print()
print("  Берём первую из %d сгенерированных выборок." % K_SAMPLES)
print("  Среднее квадратическое отклонение генеральной совокупности")
print("  считается неизвестным -> распределение Стьюдента.")
print()
print("  Объём выборки                n     = %d" % len(vyborka))
print("  Надёжность                   gamma = %s" % GAMMA)
print("  Число степеней свободы       k     = n - 1 = %d" % k)
print()
print("  Точечная оценка              x     = %.4f" % x_sredn)
print("  Исправленное ср. кв. откл.   s     = %.4f" % s)
print("  Квантиль Стьюдента           t     = %.4f" % t_gamma)
print()
print("  Точность оценки   delta = t * s / sqrt(n) = %.4f * %.4f / %.4f = %.4f"
      % (t_gamma, s, math.sqrt(len(vyborka)), tochnost))
print()
print("  Интервальная оценка:")
print("    x - delta < a < x + delta")
print("    %.4f < a < %.4f" % (x_sredn - tochnost, x_sredn + tochnost))
print()
print("  С надёжностью %s доверительный интервал (%.4f; %.4f)"
      % (GAMMA, x_sredn - tochnost, x_sredn + tochnost))
print("  покрывает неизвестное математическое ожидание возраста.")

if x_sredn - tochnost < mean < x_sredn + tochnost:
    print("  Генеральная средняя %.4f в интервал попала." % mean)
else:
    print("  Генеральная средняя %.4f в интервал не попала." % mean)
    print("  Это допустимо: при надёжности %s такое случается" % GAMMA)
    print("  примерно в %d%% случаев." % round((1 - GAMMA) * 100))

# Окно с графиком открываем последним, чтобы весь вывод был в консоли
plt.show()
