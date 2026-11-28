# Лабораторная работа 3.1. Проверка гипотезы о нормальном распределении.

import math
import os
import random
from statistics import NormalDist

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(FOLDER, "Москва_2021.txt")

# Уровень значимости по условию
ALPHA = 0.05

# Число параметров нормального распределения (a и sigma)
PARAMETROV = 2

# Параметры построения рядов — те же, что в предыдущих работах
GRUPP_VOZRAST = 7    # число групп интервального ряда возраста (л/р № 1)
VYBOROK = 36         # число выборок (л/р № 2)
GAMMA = 0.95         # надёжность при определении объёма выборки
DELTA = 3.0          # точность оценки математического ожидания, лет
SHAG_SREDNIH = 1     # длина интервала ряда средних, лет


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
    """Среднее квадратическое отклонение."""
    total = 0
    for v in values:
        total += (v - center) ** 2
    return (total / len(values)) ** 0.5


def ryad_vozrasta(values, grupp):
    """Интервальный ряд распределения возраста (как в л/р № 1).

    Шаг считается по размаху и округляется вверх, границы получаются
    накоплением от минимального значения.
    """
    low = min(values)
    high = max(values)
    step = math.ceil((high - low) / grupp)

    granicy = []
    for i in range(grupp + 1):
        granicy.append(low + step * i)

    chastoty = [0] * grupp
    for v in values:
        nomer = (v - low) // step
        if nomer > grupp - 1:
            nomer = grupp - 1
        chastoty[nomer] += 1

    return granicy, chastoty


def obem_vyborki(sigma, gamma, delta):
    """Объём повторной выборки n = t^2 * sigma^2 / delta^2.

    Аргумент t находится из условия Ф(t) = gamma / 2. Функция Лапласа
    связана с функцией нормального распределения как Ф(t) = F(t) - 0,5,
    поэтому t — обратная функция нормального распределения.
    """
    t = NormalDist().inv_cdf((1 + gamma) / 2)
    return math.ceil((t * sigma / delta) ** 2), t


def srednie_vyborok(population, size, count):
    """Средние count выборок объёма size по схеме повторного отбора."""
    result = []
    for i in range(count):
        total = 0
        for j in range(size):
            total += random.choice(population)
        result.append(total / size)
    return result


def ryad_srednih(values, shag):
    """Интервальный ряд выборочных средних (как в л/р № 2).

    Левая граница — минимальное значение, округлённое вниз, правая —
    максимальное, округлённое вверх, длина интервала задана.
    """
    low = math.floor(min(values))
    high = math.ceil(max(values))

    granicy = []
    edge = low
    while edge <= high:
        granicy.append(edge)
        edge += shag

    chastoty = [0] * (len(granicy) - 1)
    for v in values:
        nomer = int((v - low) // shag)
        if nomer > len(chastoty) - 1:
            nomer = len(chastoty) - 1
        chastoty[nomer] += 1

    return granicy, chastoty


def laplace(z):
    """Функция Лапласа Ф(z). На бесконечностях равна -0,5 и +0,5."""
    if z == float("-inf"):
        return -0.5
    if z == float("inf"):
        return 0.5
    return 0.5 * math.erf(z / math.sqrt(2))


def nepolnaya_gamma(a, x):
    """Регуляризованная неполная гамма-функция P(a, x).

    При x < a + 1 считается разложением в ряд, иначе непрерывной
    дробью — так вычисления сходятся быстрее всего.
    """
    if x <= 0:
        return 0.0

    if x < a + 1:
        slagaemoe = 1.0 / a
        summa = slagaemoe
        n = 1
        while n < 300:
            slagaemoe *= x / (a + n)
            summa += slagaemoe
            if abs(slagaemoe) < abs(summa) * 1e-15:
                break
            n += 1
        return summa * math.exp(-x + a * math.log(x) - math.lgamma(a))

    malo = 1e-300
    b = x + 1 - a
    c = 1 / malo
    d = 1 / b
    h = d
    i = 1
    while i < 300:
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < malo:
            d = malo
        c = b + an / c
        if abs(c) < malo:
            c = malo
        d = 1 / d
        shag = d * c
        h *= shag
        if abs(shag - 1) < 1e-15:
            break
        i += 1
    return 1 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def hi2_raspredelenie(x, k):
    """Функция распределения хи-квадрат с k степенями свободы."""
    return nepolnaya_gamma(k / 2, x / 2)


def kriticheskaya_tochka(alpha, k):
    """Критическая точка хи-квадрат: такое x, что P(X > x) = alpha.

    Вместо таблицы критических точек значение вычисляется: функция
    распределения строится через неполную гамма-функцию, а нужный
    квантиль находится половинным делением.
    """
    if k < 1:
        return None

    cel = 1 - alpha
    levo = 0.0
    pravo = 1.0
    while hi2_raspredelenie(pravo, k) < cel:
        pravo *= 2

    for i in range(200):
        seredina = (levo + pravo) / 2
        if hi2_raspredelenie(seredina, k) < cel:
            levo = seredina
        else:
            pravo = seredina

    return (levo + pravo) / 2


def proverka_gipotezy(granicy, chastoty, alpha, nazvanie):
    """Проверка нулевой гипотезы о нормальном распределении
    по критерию согласия Пирсона.

    Аргументы: границы интервалов, эмпирические частоты и уровень
    значимости. Печатает таблицу расчёта и возвращает наблюдаемое
    значение критерия, критическую точку и число степеней свободы.
    """
    if len(granicy) != len(chastoty) + 1:
        print()
        print(nazvanie)
        print("  ошибка в исходных данных: границ должно быть на одну больше,")
        print("  чем частот, а задано %d и %d" % (len(granicy), len(chastoty)))
        return None, None, None

    s = len(chastoty)
    n = sum(chastoty)

    serediny = []
    for i in range(s):
        serediny.append((granicy[i] + granicy[i + 1]) / 2)

    sredn = average_vzveshennoe(serediny, chastoty)
    sigma = sko_vzveshennoe(serediny, chastoty, sredn)

    print()
    print(nazvanie)
    print("=" * 78)
    print("  объём выборки n ......... %d" % n)
    print("  число интервалов s ...... %d" % s)
    print("  выборочная средняя ...... %.4f" % sredn)
    print("  выборочное СКО .......... %.4f" % sigma)
    print()
    print("   i    x_i   x_i+1      z_i    z_i+1    Ф(z_i)  Ф(z_i+1)"
          "     p_i     n'_i    n_i")
    print("  " + "-" * 76)

    hi2 = 0
    summa_p = 0
    summa_teor = 0

    for i in range(s):
        if i == 0:
            z_levoe = float("-inf")
        else:
            z_levoe = (granicy[i] - sredn) / sigma

        if i == s - 1:
            z_pravoe = float("inf")
        else:
            z_pravoe = (granicy[i + 1] - sredn) / sigma

        f_levoe = laplace(z_levoe)
        f_pravoe = laplace(z_pravoe)

        p = f_pravoe - f_levoe
        teor = n * p

        hi2 += (chastoty[i] - teor) ** 2 / teor
        summa_p += p
        summa_teor += teor

        if i == 0:
            podpis_l = "  -oo"
        else:
            podpis_l = "%5.2f" % z_levoe

        if i == s - 1:
            podpis_p = "  +oo"
        else:
            podpis_p = "%5.2f" % z_pravoe

        print("  %2d %6.1f %7.1f    %s    %s   %7.4f   %7.4f  %6.4f %8.2f %6d"
              % (i + 1, granicy[i], granicy[i + 1], podpis_l, podpis_p,
                 f_levoe, f_pravoe, p, teor, chastoty[i]))

    print("  " + "-" * 76)
    print("  итого %56.4f %8.2f %6d" % (summa_p, summa_teor, n))

    k = s - 1 - PARAMETROV
    hi2_kr = kriticheskaya_tochka(alpha, k)

    print()
    print("  число степеней свободы  k = s - 1 - r = %d - 1 - %d = %d"
          % (s, PARAMETROV, k))
    print("  уровень значимости      alpha = %s" % alpha)
    print("  хи2 наблюдаемое ......... %.4f" % hi2)

    if hi2_kr is None:
        print("  критерий неприменим: число степеней свободы должно быть")
        print("  положительным, а интервалов слишком мало (нужно хотя бы 4)")
        return hi2, None, k

    print("  хи2 критическое ......... %.4f" % hi2_kr)

    return hi2, hi2_kr, k


def average_vzveshennoe(serediny, chastoty):
    """Выборочная средняя интервального ряда."""
    summa = 0
    for i in range(len(serediny)):
        summa += serediny[i] * chastoty[i]
    return summa / sum(chastoty)


def sko_vzveshennoe(serediny, chastoty, srednyaya):
    """Выборочное среднее квадратическое отклонение интервального ряда."""
    summa = 0
    for i in range(len(serediny)):
        summa += (serediny[i] - srednyaya) ** 2 * chastoty[i]
    return (summa / sum(chastoty)) ** 0.5


def vyvod(nazvanie, hi2, hi2_kr):
    """Вывод о нормальности распределения."""
    if hi2_kr is None:
        print("  %s: критерий неприменим, вывод сделать нельзя." % nazvanie)
    elif hi2 > hi2_kr:
        print("  %s: хи2набл = %.4f больше хи2кр = %.4f, наблюдаемое"
              % (nazvanie, hi2, hi2_kr))
        print("  значение попало в критическую область, нулевая гипотеза")
        print("  ОТВЕРГАЕТСЯ — распределение не является нормальным.")
    else:
        print("  %s: хи2набл = %.4f меньше хи2кр = %.4f, нет оснований"
              % (nazvanie, hi2, hi2_kr))
        print("  отвергнуть нулевую гипотезу — данные согласуются")
        print("  с нормальным законом.")


# ----------------------------------------------------------------------

print("ПРОВЕРКА ГИПОТЕЗЫ О НОРМАЛЬНОМ РАСПРЕДЕЛЕНИИ")
print("Нулевая гипотеза H0: случайная величина распределена нормально")
print("Критерий согласия Пирсона, уровень значимости alpha = %s" % ALPHA)

# Исходные данные: генеральная совокупность читается из файла
data = load(DATA_FILE)
sredn_gen = average(data)
sigma_gen = std_dev(data, sredn_gen)

print()
print("Генеральная совокупность: N = %d,  M(X) = %.4f,  sigma = %.4f"
      % (len(data), sredn_gen, sigma_gen))

# Ряд 1 — интервальный ряд возраста, строится по файлу
granicy_v, chastoty_v = ryad_vozrasta(data, GRUPP_VOZRAST)

# Ряд 2 — интервальный ряд средних, выборки генерируются случайно
razmer, t = obem_vyborki(sigma_gen, GAMMA, DELTA)
srednie = srednie_vyborok(data, razmer, VYBOROK)
granicy_s, chastoty_s = ryad_srednih(srednie, SHAG_SREDNIH)

print("Объём одной выборки n = %d (t = %.4f),  выборок %d"
      % (razmer, t, VYBOROK))

hi2_v, kr_v, k_v = proverka_gipotezy(granicy_v, chastoty_v, ALPHA,
                                     "1. ВОЗРАСТ (л/р № 1)")

hi2_s, kr_s, k_s = proverka_gipotezy(granicy_s, chastoty_s, ALPHA,
                                     "2. СРЕДНИЙ ВОЗРАСТ (л/р № 2)")

print()
print("АНАЛИЗ РЕЗУЛЬТАТОВ")
print("=" * 78)
vyvod("Возраст", hi2_v, kr_v)
print()
vyvod("Средний возраст", hi2_s, kr_s)
