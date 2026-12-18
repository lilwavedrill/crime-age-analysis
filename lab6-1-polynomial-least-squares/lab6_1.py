"""Лабораторная работа 6.1. Метод наименьших квадратов.

Исходные данные — дискретный ряд распределения возраста людей, совершивших
преступления в Москве в 2021 году, и результат ЛР 5: показатель степени
полинома равен 5.

Полином степени m линеаризируется заменой z1=x, z2=x², ..., zm=x^m.
После этого применяется множественная линейная регрессия:
    y = theta0 + theta1*z1 + ... + thetam*zm.

Универсальная функция least_squares принимает число факторов m, сами факторы
X ⊂ R^m и отклики Y ⊂ R^1, решает нормальные уравнения без NumPy.

Запуск:
    python3 lab6_1.py
    python3 lab6_1.py --degree 3
    python3 lab6_1.py другой_файл.txt --output график.png --no-show
"""

import argparse
import math
import os

import matplotlib.pyplot as plt

FOLDER = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FILE = os.path.join(FOLDER, "Москва_2021.txt")
DEFAULT_PLOT = os.path.join(FOLDER, "мнк_полиномы.png")
DEGREE_FROM_LR5 = 5
COMPARISON_DEGREE = 3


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
        raise ValueError("Для регрессии нужны хотя бы две различные точки")
    return xs, [frequencies[x] for x in xs]


def polynomial_factors(xs, degree):
    """Линеаризация полинома: z_j = x^j, j = 1..degree."""
    if degree < 1:
        raise ValueError("Степень полинома должна быть положительной")
    return [[x ** power for x in xs] for power in range(1, degree + 1)]


def invert_matrix(matrix):
    """Обратная матрица методом Гаусса–Жордана с частичным выбором главного элемента."""
    size = len(matrix)
    augmented = []
    for row in range(size):
        identity_row = [1.0 if column == row else 0.0
                        for column in range(size)]
        augmented.append(list(matrix[row]) + identity_row)

    for column in range(size):
        pivot = max(range(column, size),
                    key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ArithmeticError("Матрица CᵀC вырождена, обратной нет")
        if pivot != column:
            augmented[column], augmented[pivot] = (
                augmented[pivot], augmented[column])

        divisor = augmented[column][column]
        for item in range(2 * size):
            augmented[column][item] /= divisor
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            for item in range(2 * size):
                augmented[row][item] -= factor * augmented[column][item]

    return [row[size:] for row in augmented]


def transpose(matrix):
    """Возвращает Cᵀ для матрицы измерений C."""
    return [list(row) for row in zip(*matrix)]


def multiply_matrices(left, right):
    """Матричное произведение left·right."""
    right_transposed = transpose(right)
    return [[sum(left_value * right_value
                 for left_value, right_value in zip(left_row, right_column))
             for right_column in right_transposed]
            for left_row in left]


def multiply_matrix_vector(matrix, vector):
    """Матрично-векторное произведение matrix·vector."""
    return [sum(row[i] * vector[i] for i in range(len(vector)))
            for row in matrix]


def normal_equations(design, responses):
    """Формула (2.8): CᵀC·theta = Cᵀy.

    design — матрица C, c_transpose — Cᵀ, ctc — CᵀC, cty — Cᵀy.
    """
    c_transpose = transpose(design)
    ctc = multiply_matrices(c_transpose, design)
    cty = multiply_matrix_vector(c_transpose, responses)
    return ctc, cty


def least_squares(factor_count, factors, responses):
    """Универсальный МНК для m факторов и одномерного отклика.

    factors — список из m рядов факторов, каждый ряд содержит n измерений.
    responses — n значений y. Возвращает параметры theta от theta0 до thetam.
    """
    if factor_count < 1:
        raise ValueError("Число факторов m должно быть положительным")
    if len(factors) != factor_count:
        raise ValueError("Передано %d факторов вместо %d" %
                         (len(factors), factor_count))
    if not responses:
        raise ValueError("Вектор откликов пуст")
    count = len(responses)
    if any(len(factor) != count for factor in factors):
        raise ValueError("Все факторы и отклик должны иметь одинаковую длину")
    if count <= factor_count:
        raise ArithmeticError("Число измерений должно быть больше числа факторов")

    design = []
    for index in range(count):
        design.append([1.0] + [factors[j][index]
                               for j in range(factor_count)])

    # Формула: theta_МНК = (CᵀC)⁻¹ · Cᵀ · y.
    normal_matrix, right_side = normal_equations(design, responses)
    normal_inverse = invert_matrix(normal_matrix)
    theta = multiply_matrix_vector(normal_inverse, right_side)
    return {
        "theta": theta,
        "design": design,
        "normal_matrix": normal_matrix,
        "normal_inverse": normal_inverse,
        "right_side": right_side,
    }


def predict(factors, theta):
    """Прогнозы по линеаризованной модели."""
    count = len(factors[0]) if factors else 0
    result = []
    for index in range(count):
        value = theta[0]
        for power in range(1, len(theta)):
            value += theta[power] * factors[power - 1][index]
        result.append(value)
    return result


def determination(responses, fitted):
    """SSE, SST и коэффициент детерминации R²."""
    center = sum(responses) / len(responses)
    residuals = [y - y_hat for y, y_hat in zip(responses, fitted)]
    sse = sum(error * error for error in residuals)
    sst = sum((y - center) ** 2 for y in responses)
    if sst <= 0:
        raise ValueError("R² не определён при SST=0")
    return {
        "fitted": fitted,
        "residuals": residuals,
        "sse": sse,
        "sst": sst,
        "r2": 1 - sse / sst,
    }


def fit_polynomial(xs, ys, degree):
    """Линеаризует полином заданной степени и применяет универсальный МНК."""
    factors = polynomial_factors(xs, degree)
    result = least_squares(degree, factors, ys)
    fitted = predict(factors, result["theta"])
    quality = determination(ys, fitted)
    return {
        "degree": degree,
        "factors": factors,
        "theta": result["theta"],
        **quality,
    }


def coefficient_text(value):
    """Короткий вид коэффициента для таблицы."""
    return "%.8e" % value


def equation_text(theta):
    """Уравнение в исходных обозначениях x."""
    equation = "y(x) = %s" % coefficient_text(theta[0])
    for power in range(1, len(theta)):
        equation += " %s %s*x^%d" % (
            "+" if theta[power] >= 0 else "-",
            coefficient_text(abs(theta[power])), power)
    return equation


def print_model(model):
    degree = model["degree"]
    theta = model["theta"]
    print("МОДЕЛЬ СТЕПЕНИ %d" % degree)
    print("-" * 76)
    print("  Линеаризация: z1=x, z2=x², ..., z%d=x^%d" % (degree, degree))
    print("  Число факторов m = %d; параметров = %d" % (degree, len(theta)))
    for power in range(len(theta)):
        print("  theta%d = %s" % (power, coefficient_text(theta[power])))
    print("  Уравнение в исходных обозначениях:")
    print("  " + equation_text(theta))
    print("  SSE = %.10f" % model["sse"])
    print("  SST = %.10f" % model["sst"])
    print("  R² = %.10f" % model["r2"])
    print()


def print_report(xs, ys, degrees):
    models = [fit_polynomial(xs, ys, degree) for degree in degrees]

    print("ЛАБОРАТОРНАЯ РАБОТА 6.1. МЕТОД НАИМЕНЬШИХ КВАДРАТОВ")
    print("=" * 76)
    print("X — возраст, Y — частота этого возраста")
    print("Исходных наблюдений N = %d; различных пар n = %d" %
          (sum(ys), len(xs)))
    print("Степень из ЛР 5 = %d; дополнительная степень = %d" %
          (DEGREE_FROM_LR5, COMPARISON_DEGREE))

    print("\n1. УНИВЕРСАЛЬНЫЙ МНК-АЛГОРИТМ")
    print("  Аргументы функции: m, X⊂R^m, Y⊂R^1.")
    print("  Матрица измерений C содержит столбцы [1, z1, ..., zm].")
    print("  Формула (2.8): CᵀC·theta = Cᵀy.")
    print("  Формула лекции (2.9): theta_МНК = (CᵀC)⁻¹·Cᵀ·y.")
    print("  В коде: design = C; c_transpose = Cᵀ; ctc = CᵀC; cty = Cᵀy;")
    print("          normal_inverse = (CᵀC)⁻¹; theta = normal_inverse·cty.")
    print("  Обратная матрица вычисляется методом Гаусса–Жордана с частичным выбором главного элемента.")

    print("\n2. ПАРАМЕТРИЧЕСКАЯ ИДЕНТИФИКАЦИЯ ПОЛИНОМОВ")
    for model in models:
        print_model(model)

    print("3. СРАВНЕНИЕ КАЧЕСТВА МОДЕЛЕЙ")
    best = max(models, key=lambda item: item["r2"])
    other = min(models, key=lambda item: item["r2"])
    print("  R² полинома степени %d = %.10f" % (best["degree"], best["r2"]))
    print("  R² полинома степени %d = %.10f" % (other["degree"], other["r2"]))
    print("  Разность R² = %.10f" % (best["r2"] - other["r2"]))
    print("  Полином степени %d описывает данные немного лучше." % best["degree"])
    return models


def plot_models(xs, ys, models, output, show):
    """Корреляционное поле и графики двух полиномов."""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.scatter(xs, ys, s=38, color="#1769aa", edgecolor="white",
               linewidth=0.5, label="Дискретный ряд (x; y)", zorder=3)
    grid_count = 400
    grid = [min(xs) + (max(xs) - min(xs)) * i / (grid_count - 1)
            for i in range(grid_count)]
    styles = {5: ("#c62828", "-", "Полином 5-й степени"),
              3: ("#00695c", "--", "Полином 3-й степени")}
    for model in models:
        degree = model["degree"]
        color, linestyle, label = styles.get(
            degree, ("#6a1b4d", ":", "Полином %d-й степени" % degree))
        grid_factors = polynomial_factors(grid, degree)
        grid_y = predict(grid_factors, model["theta"])
        ax.plot(grid, grid_y, color=color, linestyle=linestyle, linewidth=2.0,
                label="%s, R² = %.4f" % (label, model["r2"]), zorder=2)
    ax.set_title("МНК: полиномы 5-й и 3-й степени", fontsize=14)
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
    print("\n4. ГРАФИКИ ПОЛУЧЕННЫХ ЗАВИСИМОСТЕЙ")
    print("  График сохранён: %s" % os.path.abspath(output))
    if show:
        plt.show()
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default=DEFAULT_FILE,
                        help="файл с исходными наблюдениями")
    parser.add_argument("--degree", type=int, choices=(3, 5),
                        help="вычислить только одну степень, 3 или 5")
    parser.add_argument("--output", default=DEFAULT_PLOT,
                        help="имя файла для графика")
    parser.add_argument("--no-plot", action="store_true",
                        help="не строить график")
    parser.add_argument("--no-show", action="store_true",
                        help="сохранить график, не открывать окно")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        degrees = [args.degree] if args.degree else [5, 3]
        values = load(args.data)
        xs, ys = discrete_pairs(values)
        models = print_report(xs, ys, degrees)
        if not args.no_plot:
            plot_models(xs, ys, models, args.output, not args.no_show)
    except (ValueError, ArithmeticError) as error:
        raise SystemExit("Ошибка: %s" % error)


if __name__ == "__main__":
    main()
