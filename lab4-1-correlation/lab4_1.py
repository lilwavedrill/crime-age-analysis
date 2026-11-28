"""Лабораторная работа 4.1. Корреляционная зависимость.

Исходные данные — возраст лиц, совершивших преступления в Москве в 2021 году.
Каждая пара для анализа — (возраст X, частота этого возраста Y). Если в файле
N наблюдений и k различных возрастов, для критерия используется n = k пар.

Лекция 7: ковариация (3.3), коэффициент Пирсона (3.4), проверка значимости
на с. 14–17. Критическая точка Стьюдента вычисляется численно, без SciPy.

Запуск:
    python3 lab4_1.py
    python3 lab4_1.py другой_файл.txt --table
    python3 lab4_1.py --alpha 0.01 --output результат.png --no-show
"""

import argparse
import math
import os

import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")
DEFAULT_PLOT = os.path.join(FOLDER, "корреляционное_поле.png")
ALPHA = 0.05


def load(path):
    """Читает числовые наблюдения из файла и проверяет их корректность."""
    if not os.path.isfile(path):
        raise ValueError("Файл не найден: %s" % path)
    values = []
    with open(path, encoding="utf-8") as src:
        for token in src.read().split():
            try:
                value = float(token.replace(",", "."))
            except ValueError:
                raise ValueError("В файле встретилось не число: %r" % token)
            if not math.isfinite(value):
                raise ValueError("Значение должно быть конечным: %r" % token)
            values.append(int(value) if value.is_integer() else value)
    if not values:
        raise ValueError("Файл пуст: %s" % path)
    return values


def discrete_pairs(values):
    """Возвращает пары (x_i, y_i): варианта и её частота."""
    frequencies = {}
    for value in values:
        frequencies[value] = frequencies.get(value, 0) + 1
    xs = sorted(frequencies)
    ys = [frequencies[x] for x in xs]
    return xs, ys


def mean(values):
    if not values:
        raise ValueError("Нельзя вычислить среднее пустого ряда")
    return sum(values) / len(values)


def covariance(xs, ys):
    """Выборочная ковариация по формуле (3.3), деление на n."""
    check_pairs(xs, ys)
    x_mean = mean(xs)
    y_mean = mean(ys)
    return sum((x - x_mean) * (y - y_mean)
               for x, y in zip(xs, ys)) / len(xs)


def standard_deviation(values):
    """СКО результатов наблюдений: деление суммы квадратов на n."""
    center = mean(values)
    return math.sqrt(sum((value - center) ** 2
                         for value in values) / len(values))


def check_pairs(xs, ys):
    if len(xs) != len(ys):
        raise ValueError("Ряды X и Y должны иметь одинаковую длину")
    if len(xs) < 3:
        raise ValueError("Для проверки корреляции нужно не менее трёх пар")


def correlation_statistics(xs, ys):
    """Вычисляет все величины, необходимые для коэффициента Пирсона."""
    check_pairs(xs, ys)
    x_mean = mean(xs)
    y_mean = mean(ys)
    cov = covariance(xs, ys)
    sigma_x = standard_deviation(xs)
    sigma_y = standard_deviation(ys)
    if sigma_x == 0 or sigma_y == 0:
        raise ValueError("Корреляция не определена при нулевом СКО")
    r = cov / (sigma_x * sigma_y)
    return {
        "n": len(xs),
        "x_mean": x_mean,
        "y_mean": y_mean,
        "covariance": cov,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
        "r": r,
    }


def pearson_correlation(xs, ys):
    """Коэффициент линейной корреляции Пирсона, формула (3.4)."""
    return correlation_statistics(xs, ys)["r"]


def interpret_correlation(r):
    """Интерпретация по шкале из лекции 7, с. 12."""
    strength = abs(r)
    if strength == 0:
        return "линейная связь отсутствует"
    if strength == 1:
        return "функциональная линейная связь"
    if strength <= 0.3:
        text = "слабая"
    elif strength <= 0.5:
        text = "умеренная"
    elif strength <= 0.7:
        text = "заметная"
    else:
        text = "сильная"
    return text + (" прямая" if r > 0 else " обратная") + " линейная связь"


def observed_t(r, n):
    """Наблюдаемое значение T = r*sqrt(n-2)/sqrt(1-r^2)."""
    if n < 3:
        raise ValueError("Число степеней свободы n-2 должно быть положительным")
    if abs(r) == 1:
        return math.copysign(math.inf, r)
    return r * math.sqrt(n - 2) / math.sqrt(1 - r * r)


def beta_continued_fraction(a, b, x):
    """Вспомогательная непрерывная дробь для неполной бета-функции."""
    tiny = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    result = d
    for m in range(1, 301):
        m2 = 2 * m
        term = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + term * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + term / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        result *= d * c
        term = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + term * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + term / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < 3e-14:
            return result
    raise ArithmeticError("Неполная бета-функция не сошлась")


def regularized_beta(x, a, b):
    """Регуляризованная неполная бета-функция I_x(a, b)."""
    if not 0.0 <= x <= 1.0 or a <= 0 or b <= 0:
        raise ValueError("Некорректные аргументы бета-функции")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def student_cdf(value, degrees):
    """Функция распределения Стьюдента с degrees степенями свободы."""
    if degrees <= 0:
        raise ValueError("Число степеней свободы должно быть положительным")
    if math.isinf(value):
        return 1.0 if value > 0 else 0.0
    x = degrees / (degrees + value * value)
    tail = 0.5 * regularized_beta(x, degrees / 2.0, 0.5)
    return 1.0 - tail if value >= 0 else tail


def student_critical(alpha, degrees):
    """Двусторонняя критическая точка: квантиль уровня 1-alpha/2."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("Уровень значимости должен быть между 0 и 1")
    target = 1.0 - alpha / 2.0
    left = 0.0
    right = 1.0
    while student_cdf(right, degrees) < target:
        right *= 2.0
    for _ in range(160):
        middle = (left + right) / 2.0
        if student_cdf(middle, degrees) < target:
            left = middle
        else:
            right = middle
    return (left + right) / 2.0


def linear_regression(xs, ys):
    """Прямая y = a + b*x только для визуализации линейного тренда."""
    stats = correlation_statistics(xs, ys)
    slope = stats["covariance"] / stats["sigma_x"] ** 2
    intercept = stats["y_mean"] - slope * stats["x_mean"]
    return intercept, slope


def print_pairs(xs, ys, x_mean, y_mean):
    print("\nТаблица пар и произведений отклонений")
    print("  i     x_i      y_i       (x_i-x_ср)*(y_i-y_ср)")
    print("  " + "-" * 54)
    for i, (x, y) in enumerate(zip(xs, ys), 1):
        product = (x - x_mean) * (y - y_mean)
        print("  %2d  %7g  %7d  %20.4f" % (i, x, y, product))


def print_report(xs, ys, total, alpha, show_table):
    stats = correlation_statistics(xs, ys)
    n = stats["n"]
    r = stats["r"]
    degrees = n - 2
    t_value = observed_t(r, n)
    t_critical = student_critical(alpha, degrees)

    print("ЛАБОРАТОРНАЯ РАБОТА 4.1. КОРРЕЛЯЦИОННАЯ ЗАВИСИМОСТЬ")
    print("=" * 68)
    print("X — возраст, Y — частота этого возраста")
    print("Исходных наблюдений N = %d; различных пар n = %d" % (total, n))
    print("Сумма частот Y = %d (контроль исходного объёма)" % sum(ys))
    if show_table:
        print_pairs(xs, ys, stats["x_mean"], stats["y_mean"])

    print("\n1. КОВАРИАЦИЯ И КОЭФФИЦИЕНТ ПИРСОНА")
    print("  x_ср = %.10f лет" % stats["x_mean"])
    print("  y_ср = %.10f" % stats["y_mean"])
    print("  cov(X,Y) = %.10f" % stats["covariance"])
    print("  sigma_X = %.10f лет" % stats["sigma_x"])
    print("  sigma_Y = %.10f" % stats["sigma_y"])
    print("  r_xy = cov(X,Y)/(sigma_X*sigma_Y) = %.10f" % r)
    print("  Интерпретация: %s (|r| = %.4f)." %
          (interpret_correlation(r), abs(r)))

    print("\n2. ПРОВЕРКА ЗНАЧИМОСТИ КОЭФФИЦИЕНТА КОРРЕЛЯЦИИ")
    print("  H0: rho_xy = 0;  H1: rho_xy != 0")
    print("  alpha = %.4f; критическая область двусторонняя" % alpha)
    print("  k = n - 2 = %d" % degrees)
    print("  t_набл = r*sqrt(n-2)/sqrt(1-r^2) = %.10f" % t_value)
    print("  t_кр(alpha;k) = %.10f" % t_critical)
    print("  |t_набл| = %.10f" % abs(t_value))
    if abs(t_value) > t_critical:
        print("  |t_набл| > t_кр: H0 ОТВЕРГАЕТСЯ.")
        print("  Выборочный коэффициент корреляции статистически значим.")
    else:
        print("  |t_набл| <= t_кр: нет оснований отвергнуть H0.")
        print("  Выборочный коэффициент корреляции статистически незначим.")

    print("\nОБЩИЙ ВЫВОД")
    print("  Между возрастом и частотой преступлений: %s." %
          interpret_correlation(r))
    print("  Корреляция показывает связь, но сама по себе не доказывает причинность.")
    return stats, t_value, t_critical


def plot_correlation_field(xs, ys, r, output, show):
    """Строит корреляционное поле и вспомогательную линию тренда."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(xs, ys, s=44, color="#1769aa", edgecolor="white",
               linewidth=0.6, label="Наблюдённые пары (x, y)", zorder=3)
    intercept, slope = linear_regression(xs, ys)
    line_x = [min(xs), max(xs)]
    line_y = [intercept + slope * x for x in line_x]
    ax.plot(line_x, line_y, color="#c62828", linestyle="--", linewidth=1.8,
            label="Линейный тренд: y = %.3f %+.3f*x" % (intercept, slope))
    ax.set_title("Корреляционное поле: возраст и частота преступлений\n"
                 "r = %.6f" % r, fontsize=14)
    ax.set_xlabel("Возраст X, лет")
    ax.set_ylabel("Частота Y, число наблюдений")
    ax.grid(alpha=0.25)
    ax.legend()
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    directory = os.path.dirname(os.path.abspath(output))
    os.makedirs(directory, exist_ok=True)
    fig.savefig(output, dpi=180)
    print("\n3. КОРРЕЛЯЦИОННОЕ ПОЛЕ")
    print("  График сохранён: %s" % os.path.abspath(output))
    if show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--alpha", type=float, default=ALPHA,
                        help="уровень значимости, по умолчанию 0.05")
    parser.add_argument("--output", default=DEFAULT_PLOT,
                        help="имя файла для корреляционного поля")
    parser.add_argument("--table", action="store_true",
                        help="дополнительно вывести все пары и отклонения")
    parser.add_argument("--no-plot", action="store_true",
                        help="не строить график")
    parser.add_argument("--no-show", action="store_true",
                        help="сохранить график, не открывать окно")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        values = load(args.data)
        xs, ys = discrete_pairs(values)
        stats, _, _ = print_report(xs, ys, len(values), args.alpha, args.table)
        if not args.no_plot:
            plot_correlation_field(xs, ys, stats["r"], args.output,
                                   not args.no_show)
    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
