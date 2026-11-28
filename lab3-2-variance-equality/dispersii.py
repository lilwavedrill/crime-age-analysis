# Лабораторная работа 3.2. Гипотеза о равенстве дисперсий.

import math
import os
import random
from statistics import NormalDist

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "Москва_2021.txt")

# Уровень значимости по условию
ALPHA = 0.05

# Параметры отбора — те же, что в л/р № 2
GAMMA = 0.95         # надёжность при определении объёма выборки
DELTA = 3.0          # точность оценки математического ожидания, лет


def load(filename):
    """Чтение генеральной совокупности из файла."""
    values = []
    with open(filename, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                values.append(int(line))
    return values


def average(values):
    """Среднее арифметическое."""
    total = 0
    for v in values:
        total += v
    return total / len(values)


def std_dev(values, center):
    """Среднее квадратическое отклонение генеральной совокупности."""
    total = 0
    for v in values:
        total += (v - center) ** 2
    return (total / len(values)) ** 0.5


def obem_vyborki(sigma, gamma, delta):
    """Объём повторной выборки n = t^2 * sigma^2 / delta^2 (как в л/р № 2).

    t находится из условия Ф(t) = gamma / 2; функция Лапласа связана
    с функцией нормального распределения как Ф(t) = F(t) - 0,5.
    """
    t = NormalDist().inv_cdf((1 + gamma) / 2)
    return math.ceil((t * sigma / delta) ** 2), t


def sluchaynaya_vyborka(population, size):
    """Выборка объёма size по схеме повторного отбора."""
    vyborka = []
    for i in range(size):
        vyborka.append(random.choice(population))
    return vyborka


def ispravlennaya_dispersiya(values):
    """Исправленная дисперсия s^2 = сумма (x - x_ср)^2 / (n - 1).

    Делим на n - 1, а не на n: это несмещённая оценка генеральной
    дисперсии (поправка Бесселя).
    """
    sredn = average(values)
    total = 0
    for v in values:
        total += (v - sredn) ** 2
    return total / (len(values) - 1)


def nepolnaya_beta_drob(a, b, x):
    """Непрерывная дробь для неполной бета-функции."""
    malo = 1e-300
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = 1.0
    d = 1 - qab * x / qap
    if abs(d) < malo:
        d = malo
    d = 1 / d
    h = d
    m = 1
    while m <= 300:
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        if abs(d) < malo:
            d = malo
        c = 1 + aa / c
        if abs(c) < malo:
            c = malo
        d = 1 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        if abs(d) < malo:
            d = malo
        c = 1 + aa / c
        if abs(c) < malo:
            c = malo
        d = 1 / d
        shag = d * c
        h *= shag
        if abs(shag - 1) < 1e-15:
            break
        m += 1
    return h


def nepolnaya_beta(a, b, x):
    """Регуляризованная неполная бета-функция I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    mnozhitel = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                         + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return mnozhitel * nepolnaya_beta_drob(a, b, x) / a
    return 1 - mnozhitel * nepolnaya_beta_drob(b, a, 1 - x) / b


def fisher_raspredelenie(f, k1, k2):
    """Функция распределения Фишера–Снедекора со степенями свободы k1, k2."""
    if f <= 0:
        return 0.0
    return nepolnaya_beta(k1 / 2, k2 / 2, k1 * f / (k1 * f + k2))


def kriticheskaya_tochka(alpha, k1, k2):
    """Критическая точка F_кр(alpha; k1; k2): такое F, что P(F > F_кр) = alpha.

    Вместо таблицы значение вычисляется: функция распределения Фишера
    строится через неполную бета-функцию, нужная точка ищется
    половинным делением.
    """
    cel = 1 - alpha
    levo = 0.0
    pravo = 1.0
    while fisher_raspredelenie(pravo, k1, k2) < cel:
        pravo *= 2

    for i in range(200):
        seredina = (levo + pravo) / 2
        if fisher_raspredelenie(seredina, k1, k2) < cel:
            levo = seredina
        else:
            pravo = seredina

    return (levo + pravo) / 2


def proverka_ravenstva(vyborka_1, vyborka_2, alpha):
    """Проверка нулевой гипотезы H0: D1 = D2 по критерию Фишера–Снедекора.

    Принимает две выборки и уровень значимости. Критерий — отношение
    большей исправленной дисперсии к меньшей, поэтому выборка с большей
    дисперсией берётся первой. Возвращает исправленные дисперсии, объёмы,
    степени свободы и наблюдаемое значение F.
    """
    s2_a = ispravlennaya_dispersiya(vyborka_1)
    s2_b = ispravlennaya_dispersiya(vyborka_2)

    print()
    print("ИСХОДНЫЕ ВЫБОРКИ")
    print("=" * 66)
    print("  выборка № 1:  n = %d,  исправленная дисперсия s^2 = %.4f"
          % (len(vyborka_1), s2_a))
    print("  выборка № 2:  n = %d,  исправленная дисперсия s^2 = %.4f"
          % (len(vyborka_2), s2_b))

    if s2_a >= s2_b:
        bolshaya, menshaya = s2_a, s2_b
        n1, n2 = len(vyborka_1), len(vyborka_2)
        nomer = 1
    else:
        bolshaya, menshaya = s2_b, s2_a
        n1, n2 = len(vyborka_2), len(vyborka_1)
        nomer = 2

    k1 = n1 - 1
    k2 = n2 - 1
    f_nabl = bolshaya / menshaya

    print()
    print("  Большая исправленная дисперсия — у выборки № %d, она идёт" % nomer)
    print("  в числитель и обозначается D1.")
    print()
    print("  большая  s1^2 = %.4f    n1 = %d    k1 = n1 - 1 = %d"
          % (bolshaya, n1, k1))
    print("  меньшая  s2^2 = %.4f    n2 = %d    k2 = n2 - 1 = %d"
          % (menshaya, n2, k2))
    print()
    print("  F наблюдаемое = s1^2 / s2^2 = %.4f / %.4f = %.4f"
          % (bolshaya, menshaya, f_nabl))

    return bolshaya, menshaya, n1, n2, k1, k2, f_nabl


def vyvod(f_nabl, f_kr):
    """Вывод по одной конкурирующей гипотезе."""
    if f_nabl < f_kr:
        print("  F_набл = %.4f < F_кр = %.4f — нет оснований отвергнуть"
              % (f_nabl, f_kr))
        print("  нулевую гипотезу: дисперсии различаются незначимо.")
    else:
        print("  F_набл = %.4f > F_кр = %.4f — нулевая гипотеза ОТВЕРГАЕТСЯ:"
              % (f_nabl, f_kr))
        print("  дисперсии различаются значимо.")


# ----------------------------------------------------------------------

print("ЛАБОРАТОРНАЯ РАБОТА 3.2. ГИПОТЕЗА О РАВЕНСТВЕ ДИСПЕРСИЙ")
print("Нулевая гипотеза H0: D1 = D2")
print("Критерий Фишера–Снедекора, уровень значимости alpha = %s" % ALPHA)

# Исходные данные: генеральная совокупность читается из файла
data = load(DATA_FILE)
sredn_gen = average(data)
sigma_gen = std_dev(data, sredn_gen)
n, t = obem_vyborki(sigma_gen, GAMMA, DELTA)

print()
print("Генеральная совокупность: N = %d,  sigma = %.4f" % (len(data), sigma_gen))
print("Объём каждой выборки n = %d (как в л/р № 2, t = %.4f)" % (n, t))

# Две случайные выборки по схеме повторного отбора
vyborka_1 = sluchaynaya_vyborka(data, n)
vyborka_2 = sluchaynaya_vyborka(data, n)

s1, s2, n1, n2, k1, k2, f_nabl = proverka_ravenstva(vyborka_1, vyborka_2, ALPHA)

# а) H1: D1 > D2 — правосторонняя критическая область, уровень alpha
f_kr_a = kriticheskaya_tochka(ALPHA, k1, k2)

print()
print("а) H1: D1 > D2 — правосторонняя критическая область")
print("=" * 66)
print("  F_кр(alpha; k1; k2) = F_кр(%s; %d; %d) = %.4f" % (ALPHA, k1, k2, f_kr_a))
print("  F наблюдаемое ......... %.4f" % f_nabl)

# б) H1: D1 != D2 — двусторонняя, достаточно правой точки на уровне alpha/2
f_kr_b = kriticheskaya_tochka(ALPHA / 2, k1, k2)

print()
print("б) H1: D1 != D2 — двусторонняя критическая область")
print("=" * 66)
print("  F_кр(alpha/2; k1; k2) = F_кр(%s; %d; %d) = %.4f"
      % (ALPHA / 2, k1, k2, f_kr_b))
print("  F наблюдаемое ......... %.4f" % f_nabl)

print()
print("АНАЛИЗ РЕЗУЛЬТАТОВ")
print("=" * 66)
print("а) H1: D1 > D2")
vyvod(f_nabl, f_kr_a)
print()
print("б) H1: D1 != D2")
vyvod(f_nabl, f_kr_b)
