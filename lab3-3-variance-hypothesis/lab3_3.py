"""Лабораторная работа 3.3 (дополнительная).

Гипотеза о равенстве генеральной дисперсии значению, полученному в ЛР 1.
Используется одна из повторных выборок, сформированных по правилам ЛР 2.
Критерий хи-квадрат из раздела 2 лекции 6.

По умолчанию выборки каждый раз новые, как в прежних работах. Для
воспроизводимого запуска можно задать --seed.

Запуск:
    python3 lab3_3.py
    python3 lab3_3.py --sample 5
    python3 lab3_3.py --seed 2026
"""

import argparse
import math
import os
import random
from statistics import NormalDist

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")

ALPHA = 0.05
GAMMA = 0.95
DELTA = 3.0
SAMPLES = 36
SAMPLE_NUMBER = 1
SEED = None


def load(path):
    """Читает исходные наблюдения и проверяет их корректность."""
    if not os.path.isfile(path):
        raise ValueError("Файл не найден: %s" % path)
    values = []
    with open(path, encoding="utf-8") as src:
        for token in src.read().split():
            try:
                value = int(token)
            except ValueError:
                raise ValueError("В файле встретилось не целое число: %r" % token)
            values.append(value)
    if len(values) < 2:
        raise ValueError("Для расчёта нужны хотя бы два наблюдения")
    return values


def mean(values):
    return sum(values) / len(values)


def variance_n(values):
    """Дисперсия ЛР 1: деление суммы квадратов отклонений на N."""
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / len(values)


def adjusted_variance(sample):
    """Исправленная дисперсия s²: деление на n − 1 (поправка Бесселя)."""
    if len(sample) < 2:
        raise ValueError("Исправленная дисперсия требует n >= 2")
    center = mean(sample)
    return sum((value - center) ** 2 for value in sample) / (len(sample) - 1)


def required_size(sigma2, gamma, delta):
    """Объём повторной выборки n = ceil(t²·sigma²/delta²), как в ЛР 2."""
    if sigma2 <= 0:
        raise ValueError("Гипотетическая дисперсия должна быть положительной")
    if not 0 < gamma < 1:
        raise ValueError("Надёжность должна быть между 0 и 1")
    if delta <= 0:
        raise ValueError("Точность должна быть положительной")
    t = NormalDist().inv_cdf((1 + gamma) / 2)
    return max(2, math.ceil(t * t * sigma2 / (delta * delta))), t


def make_samples(population, size, count, seed):
    """count повторных выборок объёма size."""
    generator = random.Random(seed)
    samples = []
    for _ in range(count):
        samples.append([generator.choice(population) for _ in range(size)])
    return samples


def regularized_gamma(a, x):
    """Регуляризованная неполная гамма-функция P(a, x)."""
    if x <= 0:
        return 0.0

    if x < a + 1:
        term = 1.0 / a
        total = term
        number = 1
        while number < 300:
            term *= x / (a + number)
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
            number += 1
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))

    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    result = d
    number = 1
    while number < 300:
        an = -number * (number - a)
        b += 2
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1 / d
        change = d * c
        result *= change
        if abs(change - 1) < 1e-15:
            break
        number += 1
    return 1 - math.exp(-x + a * math.log(x) - math.lgamma(a)) * result


def chi2_cdf(value, degrees):
    """P(χ² < value) для degrees степеней свободы."""
    return regularized_gamma(degrees / 2, value / 2)


def chi2_quantile(left_probability, degrees):
    """Точка x, для которой P(χ² < x) = left_probability."""
    if not 0 < left_probability < 1:
        raise ValueError("Вероятность квантиля должна быть между 0 и 1")
    if degrees < 1:
        raise ValueError("Число степеней свободы должно быть положительным")
    left = 0.0
    right = max(1.0, float(degrees))
    while chi2_cdf(right, degrees) < left_probability:
        right *= 2
    for _ in range(200):
        middle = (left + right) / 2
        if chi2_cdf(middle, degrees) < left_probability:
            left = middle
        else:
            right = middle
    return (left + right) / 2


def chi2_critical(right_tail, degrees):
    """Критическая точка в обозначениях лекции: P(χ² > χ²кр)=right_tail."""
    return chi2_quantile(1 - right_tail, degrees)


def print_sample(sample):
    """Выводит выбранную выборку по 10 значений в строке."""
    for start in range(0, len(sample), 10):
        part = sample[start:start + 10]
        print("  " + " ".join("%4d" % value for value in part))


def print_decision(part, alpha, sigma2, condition_reject, reject_text):
    if condition_reject:
        print(f"  Решение ({part}): χ²набл попало в критическую область.")
        conclusion = reject_text
    else:
        print(f"  Решение ({part}): χ²набл вне критической области.")
        conclusion = f"Принимаем гипотезу H₀: D(X) = {sigma2:.4f} года²."
    print(f"  Вывод ({part}) при уровне значимости α = {alpha:g}: {conclusion}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--sample", type=int, default=SAMPLE_NUMBER,
                        help="номер выбираемой выборки от 1 до 36")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="seed для повторяемости; без него выборки каждый раз новые")
    parser.add_argument("--alpha", type=float, default=ALPHA,
                        help="уровень значимости, по умолчанию 0.05")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        if not 1 <= args.sample <= SAMPLES:
            raise ValueError("Номер выборки должен быть от 1 до 36")
        if not 0 < args.alpha < 1:
            raise ValueError("Уровень значимости должен быть между 0 и 1")

        population = load(args.data)
        sigma2 = variance_n(population)
        size, t = required_size(sigma2, GAMMA, DELTA)
        samples = make_samples(population, size, SAMPLES, args.seed)
        sample = samples[args.sample - 1]

        sample_mean = mean(sample)
        sample_variance = variance_n(sample)
        adjusted = adjusted_variance(sample)
        degrees = size - 1
        observed = degrees * adjusted / sigma2
        seed_text = ("не задан, новая случайная выборка"
                     if args.seed is None else str(args.seed))

        print("ЛАБОРАТОРНАЯ РАБОТА 3.3 (ДОПОЛНИТЕЛЬНАЯ)")
        print("ГИПОТЕЗА О РАВЕНСТВЕ ДИСПЕРСИИ НЕКОТОРОМУ ЗНАЧЕНИЮ")
        print("=" * 76)
        print("H0: D(X) = sigma²; критерий хи-квадрат; alpha = %.4f" % args.alpha)

        print("\n1. ДАННЫЕ ИЗ ЛР 1 И ЛР 2")
        print("  N = %d" % len(population))
        print("  sigma² из ЛР 1 = %.10f" % sigma2)
        print("  sigma = %.10f" % math.sqrt(sigma2))
        print("  t(gamma/2) = %.6f" % t)
        print("  n = ceil(t²*sigma²/delta²) = %d" % size)
        print("  схема отбора: повторная; выборок: %d; взята № %d" %
              (SAMPLES, args.sample))
        print("  seed: %s" % seed_text)
        print("  Значения выбранной выборки:")
        print_sample(sample)

        print("\n2. НАБЛЮДАЕМОЕ ЗНАЧЕНИЕ КРИТЕРИЯ")
        print("  x_ср = %.10f" % sample_mean)
        print("  Dв (деление на n) = %.10f" % sample_variance)
        print("  s² (деление на n−1) = %.10f" % adjusted)
        print("  k = n − 1 = %d" % degrees)
        print("  χ²набл = (n−1)*s²/sigma² = %.10f" % observed)

        print("\n3. ТРИ КОНКУРИРУЮЩИЕ ГИПОТЕЗЫ")
        print("  Во всех пунктах H0 одна и та же; меняется только критическая область.")

        print("\n  а) H1: D(X) > sigma² — правосторонняя область")
        critical_a = chi2_critical(args.alpha, degrees)
        print("  χ²кр(alpha;k) = %.10f" % critical_a)
        print("  χ²набл = %.10f" % observed)
        print("  Критическая область: χ²набл > χ²кр.")
        print_decision("а", args.alpha, sigma2,
                       observed > critical_a,
                       f"Генеральная дисперсия D(X) статистически значимо больше {sigma2:.4f} года².")

        print("\n  б) H1: D(X) != sigma² — двусторонняя область")
        critical_b_left = chi2_critical(1 - args.alpha / 2, degrees)
        critical_b_right = chi2_critical(args.alpha / 2, degrees)
        print("  на каждую сторону: alpha/2 = %.4f" % (args.alpha / 2))
        print("  χ²кр1(1−alpha/2;k) = %.10f" % critical_b_left)
        print("  χ²кр2(alpha/2;k) = %.10f" % critical_b_right)
        print("  χ²набл = %.10f" % observed)
        print("  Критическая область: χ²набл < χ²кр1 или χ²набл > χ²кр2.")
        print_decision("б", args.alpha, sigma2,
                       observed < critical_b_left or observed > critical_b_right,
                       "Генеральная дисперсия D(X) статистически значимо отличается "
                       f"от {sigma2:.4f} года².")

        print("\n  в) H1: D(X) < sigma² — левосторонняя область")
        critical_c = chi2_critical(1 - args.alpha, degrees)
        print("  χ²кр(1−alpha;k) = %.10f" % critical_c)
        print("  χ²набл = %.10f" % observed)
        print("  Критическая область: χ²набл < χ²кр.")
        print_decision("в", args.alpha, sigma2,
                       observed < critical_c,
                       f"Генеральная дисперсия D(X) статистически значимо меньше {sigma2:.4f} года².")

    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
