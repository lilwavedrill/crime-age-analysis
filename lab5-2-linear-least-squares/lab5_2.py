"""Лабораторная работа 5.2. Параметрическая идентификация.

Исходные данные — дискретный ряд распределения возраста лиц, совершивших
преступления в Москве в 2021 году. X — возраст, Y — частота этого возраста.

Модель линейная: y_hat = theta0 + theta1*x. Параметры определяются методом
наименьших квадратов по формулам лекции 10 (2.5)–(2.7). Коэффициент
детерминации — по формуле (2.8) лекции 10 и (3.6) лекции 11.

Запуск:
    python3 lab5_2.py
    python3 lab5_2.py другой_файл.txt --table
    python3 lab5_2.py --output прямая.png --no-show
"""

import argparse
import math
import os

import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")
DEFAULT_PLOT = os.path.join(FOLDER, "прямая_мнк.png")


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
    if len(xs) < 2:
        raise ValueError("Для линейной модели нужно не менее двух различных x")
    return xs, [frequencies[x] for x in xs]


def mean(values):
    if not values:
        raise ValueError("Нельзя вычислить среднее пустого ряда")
    return sum(values) / len(values)


def linear_regression(xs, ys):
    """МНК-параметры theta0 и theta1 по формулам (2.11)–(2.12) лекции 11."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Для МНК нужны два ряда одинаковой длины, n >= 2")
    n = len(xs)
    sum_x = sum(xs)
    sum_y = sum(ys)
    sum_x2 = sum(x * x for x in xs)
    sum_xy = sum(x * y for x, y in zip(xs, ys))
    denominator = sum_x2 - sum_x * sum_x / n
    if denominator <= 0:
        raise ValueError("Линейная модель не определена: все значения x одинаковы")
    theta1 = (sum_xy - sum_x * sum_y / n) / denominator
    theta0 = sum_y / n - theta1 * sum_x / n
    return {
        "theta0": theta0,
        "theta1": theta1,
        "sum_x": sum_x,
        "sum_y": sum_y,
        "sum_x2": sum_x2,
        "sum_xy": sum_xy,
        "denominator": denominator,
        "numerator": sum_xy - sum_x * sum_y / n,
    }


def fitted_values(xs, theta0, theta1):
    return [theta0 + theta1 * x for x in xs]


def determination(xs, ys, theta0, theta1):
    """SSE, SST и коэффициент детерминации R²."""
    y_mean = mean(ys)
    fitted = fitted_values(xs, theta0, theta1)
    residuals = [y - y_hat for y, y_hat in zip(ys, fitted)]
    sse = sum(error * error for error in residuals)
    sst = sum((y - y_mean) ** 2 for y in ys)
    if sst <= 0:
        raise ValueError("Коэффициент детерминации не определён при SST=0")
    r2 = 1 - sse / sst
    return {
        "y_mean": y_mean,
        "fitted": fitted,
        "residuals": residuals,
        "sse": sse,
        "sst": sst,
        "r2": r2,
        "sqrt_r2": math.sqrt(max(0.0, r2)),
    }


def pearson_correlation(xs, ys):
    """Коэффициент Пирсона из ЛР 4.1."""
    x_mean = mean(xs)
    y_mean = mean(ys)
    covariance = sum((x - x_mean) * (y - y_mean)
                     for x, y in zip(xs, ys)) / len(xs)
    sigma_x = math.sqrt(sum((x - x_mean) ** 2 for x in xs) / len(xs))
    sigma_y = math.sqrt(sum((y - y_mean) ** 2 for y in ys) / len(ys))
    if sigma_x == 0 or sigma_y == 0:
        raise ValueError("Коэффициент корреляции не определён")
    return covariance / (sigma_x * sigma_y)


def print_residual_table(xs, ys, fitted, residuals):
    print("\nТаблица наблюдений, прогноза и остатков")
    print("  i     x       y        y_hat      xi = y-y_hat")
    print("  " + "-" * 54)
    for i, (x, y, y_hat, error) in enumerate(
            zip(xs, ys, fitted, residuals), 1):
        print("  %2d  %4g  %7d  %10.4f  %12.4f" % (i, x, y, y_hat, error))


def print_report(xs, ys, total_frequency, show_table):
    regression = linear_regression(xs, ys)
    quality = determination(xs, ys, regression["theta0"], regression["theta1"])
    correlation = pearson_correlation(xs, ys)

    x_mean = round(mean(xs), 4)
    y_mean = round(mean(ys), 4)
    numerator = round(regression["numerator"], 4)
    denominator = round(regression["denominator"], 4)
    theta0 = round(regression["theta0"], 4)
    theta1 = round(regression["theta1"], 4)
    sse = round(quality["sse"], 4)
    sst = round(quality["sst"], 4)
    r2 = round(quality["r2"], 4)
    sqrt_r2 = round(quality["sqrt_r2"], 4)
    r_xy = round(correlation, 4)

    print("ЛАБОРАТОРНАЯ РАБОТА 5.2. ПАРАМЕТРИЧЕСКАЯ ИДЕНТИФИКАЦИЯ")
    print("=" * 76)
    print("X — возраст, Y — частота этого возраста")
    print("Исходных наблюдений N = %d; различных пар n = %d" %
          (total_frequency, len(xs)))
    print("Сумма частот Y = %d (контроль исходного объёма)" % sum(ys))
    if show_table:
        print_residual_table(xs, ys, quality["fitted"], quality["residuals"])

    print("\n1. ЛИНЕЙНАЯ МОДЕЛЬ ПО МЕТОДУ НАИМЕНЬШИХ КВАДРАТОВ")
    print("  x_ср = %.4f лет" % x_mean)
    print("  y_ср = %.4f" % y_mean)
    print("  Sxy = sum((x-x_ср)*(y-y_ср)) = %.4f" % numerator)
    print("  Sxx = sum((x-x_ср)^2) = %.4f" % denominator)
    print("  theta1 = Sxy/Sxx = %.4f" % theta1)
    print("  theta0 = y_ср - theta1*x_ср = %.4f" % theta0)
    print("  Уравнение модели:")
    print("  y_hat(x) = %.4f %+.4f*x" % (theta0, theta1))

    print("\n2. КОЭФФИЦИЕНТ ДЕТЕРМИНАЦИИ И СРАВНЕНИЕ С КОРРЕЛЯЦИЕЙ")
    print("  SSE = sum((y-y_hat)^2) = %.4f" % sse)
    print("  SST = sum((y-y_ср)^2) = %.4f" % sst)
    print("  R^2 = 1 - SSE/SST = %.4f" % r2)
    print("  sqrt(R^2) = %.4f" % sqrt_r2)
    print("  r_xy из ЛР 4.1 = %.4f" % r_xy)
    print("  |r_xy| = %.4f" % abs(r_xy))
    print("  |sqrt(R^2)-|r_xy|| = %.4f" %
          abs(sqrt_r2 - abs(r_xy)))
    print("  Для парной линейной регрессии R^2 = r_xy^2.")
    print("  sqrt(R^2) неотрицателен, а r_xy отрицателен из-за обратной связи.")

    print("\nОБЩИЙ ВЫВОД")
    print("  Линейная модель: y_hat(x) = %.4f %+.4f*x." % (theta0, theta1))
    print("  Коэффициент детерминации R^2 = %.4f (%.4f%% объяснённой дисперсии)." %
          (r2, r2 * 100))
    return regression, quality, correlation


def plot_regression(xs, ys, regression, quality, output, show):
    """Корреляционное поле и аппроксимирующая прямая."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(xs, ys, s=44, color="#1769aa", edgecolor="white",
               linewidth=0.6, label="Дискретный ряд (x; y)", zorder=3)
    line_x = [min(xs), max(xs)]
    line_y = [regression["theta0"] + regression["theta1"] * x
              for x in line_x]
    ax.plot(line_x, line_y, color="#c62828", linestyle="--", linewidth=2.0,
            label="МНК: y = %.3f %+.3f*x" %
            (regression["theta0"], regression["theta1"]), zorder=2)
    ax.set_title("Параметрическая идентификация: линейная модель\n"
                 "R² = %.6f; r_xy = %.6f" %
                 (quality["r2"], pearson_correlation(xs, ys)), fontsize=14)
    ax.set_xlabel("Возраст X, лет")
    ax.set_ylabel("Частота Y, число наблюдений")
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    directory = os.path.dirname(os.path.abspath(output))
    os.makedirs(directory, exist_ok=True)
    fig.savefig(output, dpi=180)
    print("\n3. ГРАФИК АППРОКСИМИРУЮЩЕЙ ПРЯМОЙ")
    print("  График сохранён: %s" % os.path.abspath(output))
    if show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--output", default=DEFAULT_PLOT,
                        help="имя файла для графика")
    parser.add_argument("--table", action="store_true",
                        help="вывести прогноз и остаток для каждой пары")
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
        regression, quality, _ = print_report(
            xs, ys, sum(ys), args.table)
        if not args.no_plot:
            plot_regression(xs, ys, regression, quality,
                            args.output, not args.no_show)
    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
