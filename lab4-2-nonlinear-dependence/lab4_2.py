"""Лабораторная работа 4.2. Исследование нелинейной зависимости.

Исходные данные — возраст лиц, совершивших преступления в Москве в 2021 году.
По умолчанию используется интервальный ряд ЛР 1: семь равных интервалов,
шаг h = ceil((73 - 14) / 7) = 9 лет. Получаются границы
14, 23, 32, 41, 50, 59, 68, 77.

Дополнительно можно воспроизвести шесть групп из примера 5 лекции 7:
    python3 lab4_2.py --scheme lecture

Лекция 8: групповые характеристики (1.1), (3.1)–(3.5).
Лекция 7: корреляционное отношение (5.1), ранговая корреляция (5.2).
Повторяющимся значениям присваиваются средние ранги, как указано в лекции.

Запуск:
    python3 lab4_2.py
    python3 lab4_2.py другой_файл.txt --ranks
    python3 lab4_2.py --scheme lecture
"""

import argparse
import math
import os

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")
GROUPS = 7
LECTURE_BOUNDS = (14, 24, 30, 37, 45, 50)
LECTURE_LABELS = ("14–23", "24–29", "30–36", "37–44", "45–49", "50+")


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
    """Дискретный ряд: возраст X и частота этого возраста Y."""
    frequencies = {}
    for value in values:
        frequencies[value] = frequencies.get(value, 0) + 1
    xs = sorted(frequencies)
    return xs, [frequencies[x] for x in xs]


def mean(values):
    if not values:
        raise ValueError("Нельзя вычислить среднее пустого ряда")
    return sum(values) / len(values)


def variance(values, center=None):
    """Общая или групповая дисперсия с делением на объём совокупности."""
    if center is None:
        center = mean(values)
    return sum((value - center) ** 2 for value in values) / len(values)


def make_groups(values, scheme, count):
    """Разбивает наблюдения на группы лекции либо на равные интервалы."""
    if scheme == "lecture":
        if min(values) < LECTURE_BOUNDS[0]:
            raise ValueError("Схема лекции начинается с 14 лет; для других "
                             "данных используйте --scheme equal")
        groups = []
        for i, label in enumerate(LECTURE_LABELS):
            left = LECTURE_BOUNDS[i]
            right = (LECTURE_BOUNDS[i + 1]
                     if i + 1 < len(LECTURE_BOUNDS) else None)
            groups.append({"label": label, "left": left,
                           "right": right, "values": []})
    else:
        if count < 2:
            raise ValueError("Число равных интервалов должно быть не меньше двух")
        low = min(values)
        high = max(values)
        step = max(1, math.ceil((high - low) / count))
        groups = []
        for i in range(count):
            left = low + i * step
            right = left + step
            label = ("[%g; %g)" % (left, right) if i + 1 < count
                     else "[%g; %g]" % (left, right))
            groups.append({"label": label, "left": left,
                           "right": right, "values": []})

    for value in values:
        for i, group in enumerate(groups):
            right = group["right"]
            if value >= group["left"] and (right is None or
                                           (value < right if scheme == "lecture"
                                            or i + 1 < len(groups)
                                            else value <= right)):
                group["values"].append(value)
                break
        else:
            raise ValueError("Значение %s не попало ни в одну группу" % value)

    if any(not group["values"] for group in groups):
        raise ValueError("Получилась пустая группа; измените схему или их число")
    return groups


def variance_decomposition(values, groups):
    """Вычисляет D_вн, D_меж и проверяет формулу общей дисперсии (3.5)."""
    total_size = len(values)
    overall_mean = mean(values)
    rows = []
    within = 0.0
    between = 0.0
    for group in groups:
        group_values = group["values"]
        size = len(group_values)
        group_mean = mean(group_values)
        group_variance = variance(group_values, group_mean)
        within_part = size / total_size * group_variance
        between_part = size / total_size * (group_mean - overall_mean) ** 2
        within += within_part
        between += between_part
        rows.append({
            "label": group["label"],
            "size": size,
            "mean": group_mean,
            "variance": group_variance,
            "within_part": within_part,
            "between_part": between_part,
        })
    total = variance(values, overall_mean)
    return {
        "overall_mean": overall_mean,
        "total": total,
        "within": within,
        "between": between,
        "sum": within + between,
        "error": abs(total - within - between),
        "rows": rows,
    }


def correlation_ratio(between, total):
    """Корреляционное отношение eta = sqrt(D_меж/D_общ), формула (5.1)."""
    if total <= 0:
        raise ValueError("Корреляционное отношение не определено при D=0")
    return math.sqrt(between / total)


def average_ranks(values):
    """Ранги от 1 до n; всем связанным значениям — средний ранг."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    start = 0
    while start < n:
        end = start + 1
        while end < n and values[order[end]] == values[order[start]]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    return ranks


def pearson(xs, ys):
    """Коэффициент Пирсона; здесь применяется к рангам для контроля."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Для корреляции нужны два ряда одинаковой длины")
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean)
                    for x, y in zip(xs, ys))
    denominator = math.sqrt(sum((x - x_mean) ** 2 for x in xs)
                            * sum((y - y_mean) ** 2 for y in ys))
    if denominator == 0:
        raise ValueError("Корреляция рангов не определена")
    return numerator / denominator


def spearman(xs, ys):
    """Ранговая корреляция по формуле (5.2) лекции и контроль с учётом связок."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Для коэффициента Спирмена нужны пары одинаковой длины")
    rank_x = average_ranks(xs)
    rank_y = average_ranks(ys)
    differences = [x - y for x, y in zip(rank_x, rank_y)]
    sum_d2 = sum(d * d for d in differences)
    n = len(xs)
    lecture_r = 1.0 - 6.0 * sum_d2 / (n * (n * n - 1))
    tie_corrected_r = pearson(rank_x, rank_y)
    return {
        "rank_x": rank_x,
        "rank_y": rank_y,
        "differences": differences,
        "sum_d2": sum_d2,
        "r": lecture_r,
        "tie_corrected_r": tie_corrected_r,
    }


def strength(value):
    value = abs(value)
    if value <= 0.3:
        return "слабая"
    if value <= 0.5:
        return "умеренная"
    if value <= 0.7:
        return "заметная"
    if value < 1:
        return "сильная"
    return "функциональная"


def print_rank_table(xs, ys, result):
    print("\nПолная таблица рангов")
    print("  i     X       Y       R_X      R_Y       d        d^2")
    print("  " + "-" * 58)
    for i, (x, y, rx, ry, d) in enumerate(zip(
            xs, ys, result["rank_x"], result["rank_y"],
            result["differences"]), 1):
        print("  %2d  %5g  %6d  %8.1f  %8.1f  %7.1f  %10.2f" %
              (i, x, y, rx, ry, d, d * d))
    print("  Сумма d^2 = %.4f" % result["sum_d2"])


def print_report(values, xs, ys, groups, scheme, show_ranks):
    decomposition = variance_decomposition(values, groups)
    eta = correlation_ratio(decomposition["between"], decomposition["total"])
    ranks = spearman(xs, ys)

    print("ЛАБОРАТОРНАЯ РАБОТА 4.2. НЕЛИНЕЙНАЯ ЗАВИСИМОСТЬ")
    print("=" * 86)
    print("N = %d наблюдений; дискретный ряд содержит %d вариант" %
          (len(values), len(xs)))
    print("Схема группировки: %s" %
          ("шесть групп из примера 5 лекции 7" if scheme == "lecture"
           else "%d равных интервалов по алгоритму ЛР 1" % len(groups)))
    print("Общая средняя возраста M(X) = %.10f" % decomposition["overall_mean"])

    print("\n1. ВНУТРИГРУППОВАЯ И МЕЖГРУППОВАЯ ДИСПЕРСИИ")
    print("  Группа       N_j     x_ср_j       D_jгр     (N_j/N)*D_jгр  "
          "(N_j/N)*(x_ср_j-M)^2")
    print("  " + "-" * 84)
    for row in decomposition["rows"]:
        print("  %-10s %7d  %10.6f  %11.6f  %15.6f  %20.6f" %
              (row["label"], row["size"], row["mean"], row["variance"],
               row["within_part"], row["between_part"]))
    print("  " + "-" * 84)
    print("  Сумма      %7d  %10.6f  %11s  %15.6f  %20.6f" %
          (len(values), decomposition["overall_mean"], "",
           decomposition["within"], decomposition["between"]))
    print("\n  D_внгр = %.10f" % decomposition["within"])
    print("  D_межгр = %.10f" % decomposition["between"])
    print("  D_общ (непосредственно по всем наблюдениям) = %.10f" %
          decomposition["total"])
    print("  D_внгр + D_межгр = %.10f" % decomposition["sum"])
    print("  Абсолютная погрешность проверки = %.3e" % decomposition["error"])
    if decomposition["error"] < 1e-9:
        print("  Формула общей дисперсии (3.5) ВЫПОЛНЯЕТСЯ.")
    else:
        print("  ВНИМАНИЕ: расчёты не сошлись, формула (3.5) не выполняется.")

    print("\n2. КОРРЕЛЯЦИОННОЕ ОТНОШЕНИЕ")
    print("  eta = sqrt(D_межгр/D_общ) = %.10f" % eta)
    print("  eta^2 = %.10f (%.4f%% общей дисперсии)" %
          (eta * eta, 100 * eta * eta))
    print("  Теснота связи по принятой группировке: %s." % strength(eta))
    print("  eta не имеет знака и не показывает направление зависимости.")

    print("\n3. РАНГОВАЯ КОРРЕЛЯЦИЯ СПИРМЕНА")
    print("  Повторяющимся частотам присвоены средние ранги.")
    if show_ranks:
        print_rank_table(xs, ys, ranks)
    print("  n = %d; сумма d_i^2 = %.4f" % (len(xs), ranks["sum_d2"]))
    print("  R = 1 - 6*sum(d_i^2)/(n*(n^2-1)) = %.10f" % ranks["r"])
    print("  Интерпретация: %s обратная монотонная связь." % strength(ranks["r"]))
    print("  Контроль как корреляции Пирсона средних рангов: %.10f" %
          ranks["tie_corrected_r"])
    print("  Небольшое различие обусловлено поправкой на связанные ранги.")

    print("\nОБЩИЙ ВЫВОД")
    print("  D_общ = D_внгр + D_межгр = %.6f." % decomposition["total"])
    print("  Корреляционное отношение eta = %.6f; теснота связи: %s." %
          (eta, strength(eta)))
    print("  Спирмен R = %.6f: с ростом возраста частота в целом убывает," %
          ranks["r"])
    print("  но зависимость не является строго линейной или монотонной.")
    return decomposition, eta, ranks


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--scheme", choices=("equal", "lecture"),
                        default="equal",
                        help="способ построения групп (по умолчанию — ЛР 1)")
    parser.add_argument("--groups", type=int, default=GROUPS,
                        help="число равных интервалов для --scheme equal")
    parser.add_argument("--ranks", action="store_true",
                        help="вывести полную таблицу рангов")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        values = load(args.data)
        xs, ys = discrete_pairs(values)
        groups = make_groups(values, args.scheme, args.groups)
        print_report(values, xs, ys, groups, args.scheme, args.ranks)
    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
