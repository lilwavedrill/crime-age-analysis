"""Лабораторная работа 5.1. Структурная идентификация.

Исходные данные — дискретный ряд распределения возраста лиц, совершивших
преступления в Москве в 2021 году. X — возраст, Y — частота этого возраста.

Лекция 9: семь видов зависимостей, алгоритм структурной идентификации,
линейная интерполяция и последовательные разности. Проценты в обоих пунктах
считаются от общей суммы частот N.

Запуск:
    python3 lab5_1.py
    python3 lab5_1.py другой_файл.txt
    python3 lab5_1.py --compact
"""

import argparse
import math
import os

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")
DIFFERENCE_LIMIT_PERCENT = 2.0

MODELS = (
    ("линейная", "y = a*x + b"),
    ("степенная", "y = a*x^b"),
    ("показательная", "y = a*b^x"),
    ("гиперболическая", "y = a + b/x"),
    ("дробно-линейная", "y = x/(a*x + b)"),
    ("обратная дробно-линейная", "y = 1/(a*x + b)"),
    ("логарифмическая", "y = a*ln(x) + b"),
)


def load(path):
    """Читает исходные наблюдения и проверяет их корректность."""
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
    """Строит пары (возраст, частота) в порядке возрастания возраста."""
    frequencies = {}
    for value in values:
        frequencies[value] = frequencies.get(value, 0) + 1
    xs = sorted(frequencies)
    if len(xs) < 3:
        raise ValueError("Для интерполяции и разностей нужно не менее трёх точек")
    return xs, [frequencies[x] for x in xs]


def interpolate(xs, ys, point):
    """Линейная интерполяция экспериментального значения y_s."""
    if point < xs[0] or point > xs[-1]:
        raise ValueError("Точка %.10g вне диапазона данных" % point)
    if point in xs:
        return ys[xs.index(point)]
    left_index = max(i for i, x in enumerate(xs) if x < point)
    left_x = xs[left_index]
    right_x = xs[left_index + 1]
    left_y = ys[left_index]
    right_y = ys[left_index + 1]
    return left_y + (right_y - left_y) * (point - left_x) / (right_x - left_x)


def structural_rows(xs, ys, total_frequency):
    """Семь строк таблицы необходимых условий из лекции 9."""
    x_first, x_last = xs[0], xs[-1]
    y_first, y_last = ys[0], ys[-1]
    if x_first <= 0 or y_first <= 0 or y_last <= 0:
        raise ValueError("Для геометрических средних и логарифма x и y должны быть положительными")

    arithmetic_x = (x_first + x_last) / 2
    geometric_x = math.sqrt(x_first * x_last)
    harmonic_x = 2 * x_first * x_last / (x_first + x_last)
    arithmetic_y = (y_first + y_last) / 2
    geometric_y = math.sqrt(y_first * y_last)
    harmonic_y = 2 * y_first * y_last / (y_first + y_last)

    means = (
        (arithmetic_x, arithmetic_y),
        (geometric_x, geometric_y),
        (arithmetic_x, geometric_y),
        (harmonic_x, arithmetic_y),
        (arithmetic_x, harmonic_y),
        (harmonic_x, harmonic_y),
        (geometric_x, arithmetic_y),
    )

    rows = []
    for number, ((name, formula), (x_mean, y_mean)) in enumerate(
            zip(MODELS, means), 1):
        x_mean = round(x_mean, 1)
        y_mean = round(y_mean, 1)
        experimental_y = round(interpolate(xs, ys, x_mean), 1)
        deviation = abs(y_mean - experimental_y)
        percent = deviation / total_frequency * 100
        rows.append({
            "number": number,
            "name": name,
            "formula": formula,
            "x_mean": x_mean,
            "y_mean": y_mean,
            "experimental_y": experimental_y,
            "deviation": deviation,
            "percent": percent,
        })
    return rows


def complete_equal_series(xs, ys):
    """Возвращает ряд со всеми целыми x и значениями, интерполированными
    для пропущенных возрастов."""
    if any(int(x) != x for x in xs):
        raise ValueError("Для последовательных разностей нужны целые значения X")
    complete_x = list(range(int(xs[0]), int(xs[-1]) + 1))
    complete_y = [interpolate(xs, ys, x) for x in complete_x]
    inserted = [(x, y) for x, y in zip(complete_x, complete_y) if x not in xs]
    return complete_x, complete_y, inserted


def sequential_differences_until(values, total_frequency, limit_percent):
    """Строит разности циклом до первой степени, проходящей порог."""
    if len(values) < 2:
        raise ValueError("Для последовательных разностей нужно не менее двух значений")
    threshold = total_frequency * limit_percent / 100
    rows = [list(values)]
    summary = []
    degree = 1
    while len(rows[-1]) > 1:
        previous = rows[-1]
        row = [abs(previous[i + 1] - previous[i])
               for i in range(len(previous) - 1)]
        rows.append(row)
        maximum = max(row)
        percent = maximum / total_frequency * 100
        summary.append({"degree": degree, "maximum": maximum,
                        "percent": percent, "within": maximum <= threshold})
        if maximum <= threshold:
            return rows, threshold, summary, degree
        degree += 1
    raise ArithmeticError("Порог %.2f%% не достигнут до конца ряда разностей" %
                          limit_percent)


def print_number_row(name, values):
    print("  %s (%d значений):" % (name, len(values)))
    for start in range(0, len(values), 10):
        part = values[start:start + 10]
        print("    " + " ".join("%8.1f" % value for value in part))


def print_report(xs, ys, total_frequency, compact):
    print("ЛАБОРАТОРНАЯ РАБОТА 5.1. СТРУКТУРНАЯ ИДЕНТИФИКАЦИЯ")
    print("=" * 84)
    print("X — возраст, Y — частота этого возраста")
    print("Исходных наблюдений N = %d; различных пар n = %d" %
          (total_frequency, len(xs)))
    print("Сумма частот Y = %d (контроль исходного объёма)" % sum(ys))

    rows = structural_rows(xs, ys, total_frequency)
    best = min(rows, key=lambda row: row["deviation"])

    print("\n1. СРАВНЕНИЕ СЕМИ ВИДОВ ЗАВИСИМОСТИ")
    print("  Первая точка:  (x1; y1) = (%g; %g)" % (xs[0], ys[0]))
    print("  Последняя точка: (xn; yn) = (%g; %g)" % (xs[-1], ys[-1]))
    print("  Если x_ср_s не совпадает с возрастом ряда, y_s интерполируется линейно;")
    print("  средние и y_s округлены до десятых до расчёта Delta_s.")
    print()
    print("  №  Вид зависимости              Формула              x_ср_s   y_ср_s     y_s     Delta_s   Delta_s, %")
    print("  " + "-" * 102)
    for row in rows:
        print("  %d  %-25s %-19s %8.1f %8.1f %8.1f %10.1f %11.2f" %
              (row["number"], row["name"], row["formula"],
               row["x_mean"], row["y_mean"], row["experimental_y"],
               row["deviation"], row["percent"]))
    print("  " + "-" * 102)
    print("  min Delta_s = %.10f — строка № %d" %
          (best["deviation"], best["number"]))
    print("  ВЫБРАННАЯ СТРУКТУРА: %s, %s" % (best["name"], best["formula"]))
    print("  Доля отклонения от общей суммы частот: %.10f%%" % best["percent"])

    complete_x, complete_y, inserted = complete_equal_series(xs, ys)
    difference_rows, threshold, summary, degree = sequential_differences_until(
        complete_y, total_frequency, DIFFERENCE_LIMIT_PERCENT)

    print("\n2. ПОКАЗАТЕЛЬ СТЕПЕНИ АППРОКСИМИРУЮЩЕГО МНОГОЧЛЕНА")
    print("  Равноотстоящий ряд: x от %d до %d с шагом 1 (%d точек)" %
          (complete_x[0], complete_x[-1], len(complete_x)))
    print("  В исходном ряду отсутствуют возрасты: %s" %
          (", ".join(str(x) for x, _ in inserted) if inserted else "нет"))
    for x, y in inserted:
        print("  Линейная интерполяция: x = %d, y = %.1f" % (x, y))
    print("  Порог = %.2f%% от суммы частот = %.10f" %
          (DIFFERENCE_LIMIT_PERCENT, threshold))
    print()
    print("  Ряд разностей   максимум    максимум, % N    порог выполнен")
    print("  " + "-" * 64)
    for row in summary:
        print("  Delta^%-12d %10.1f %15.4f %16s" %
              (row["degree"], row["maximum"], row["percent"],
               "да" if row["within"] else "нет"))
    print("  " + "-" * 64)
    print("  Показатель степени многочлена: %d" % degree)
    print("  Это первая степень, для которой max(Delta^k) <= %.10f." % threshold)

    if compact:
        print("\n  Полные последовательности разностей не выведены (--compact).")
    else:
        print("\n  НАЙДЕННЫЕ ПОСЛЕДОВАТЕЛЬНЫЕ РАЗНОСТИ")
        print_number_row("Delta^1", difference_rows[1])
        for number in range(2, degree + 1):
            print_number_row("Delta^%d" % number, difference_rows[number])

    print("\nОБЩИЙ ВЫВОД")
    print("  Наилучшая из семи структур по критерию min Delta_s: %s (%s)." %
          (best["name"], best["formula"]))
    print("  Показатель степени аппроксимирующего многочлена по правилу 2%%: %d." %
          degree)
    return rows, difference_rows, summary, degree


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--compact", action="store_true",
                        help="вывести только максимумы, без полных строк разностей")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        values = load(args.data)
        xs, ys = discrete_pairs(values)
        print_report(xs, ys, sum(ys), args.compact)
    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
