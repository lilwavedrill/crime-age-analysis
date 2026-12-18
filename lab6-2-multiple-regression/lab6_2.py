"""ЛР 6.2. Множественная регрессия по статистике РФ за 2011–2021 годы."""

import csv
import math
from math import sqrt
from pathlib import Path
from statistics import correlation, mean

FACTORS = ('x1', 'x2', 'x3', 'x4', 'x5', 'x6')
ALPHA = 0.1
MIN_CORRELATION = 0.5
COLLINEARITY_LIMIT = 0.7
DATA_PATH = Path(__file__).with_name('Статистика_РФ.csv')


def load_data():
    columns = FACTORS + ('y',)
    with DATA_PATH.open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source, delimiter=';'))
    return {
        name: [float(row[name].replace(',', '.')) for row in rows]
        for name in columns
    }


def correlation_matrix(data):
    names = list(data)
    return {
        x: {y: correlation(data[x], data[y]) for y in names}
        for x in names
    }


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


def variance_analysis(responses, fitted, factor_count):
    """Факторная и остаточная дисперсии, F, p и данные для таблицы."""
    y_mean = mean(responses)
    n = len(responses)
    m = factor_count

    # Лекция 12, (1.11)–(1.13): общая, факторная и остаточная дисперсии.
    s_y_sum = sum((y - y_mean) ** 2 for y in responses)
    s_factor_sum = sum((y_hat - y_mean) ** 2 for y_hat in fitted)
    s_e_sum = sum((y - y_hat) ** 2 for y, y_hat in zip(responses, fitted))
    df_total = n - 1
    df_residual = n - m - 1
    s_y_squared = s_y_sum / df_total
    s_factor_squared = s_factor_sum / m
    s_e_squared = s_e_sum / df_residual

    # Лекция 12, (1.14): H₀: Dфакт = Dе; H₁: Dфакт > Dе.
    f_value = s_factor_squared / s_e_squared
    # Правый хвост распределения Фишера через I_x(a, b).
    x = df_residual / (df_residual + factor_count * f_value)
    p_value = regularized_beta(x, df_residual / 2, factor_count / 2)
    return {
        'total': s_y_sum, 'explained': s_factor_sum, 'residual': s_e_sum,
        'df_total': df_total, 'df_factor': factor_count,
        'df_residual': df_residual, 'ms_factor': s_factor_squared,
        'ms_total': s_y_squared, 'ms_residual': s_e_squared, 'f': f_value, 'p': p_value,
    }


def coefficient_analysis(theta, normal_inverse, ms_residual, df_residual):
    """Для каждого θⱼ возвращает оценку, стандартную ошибку, t и p."""
    # Лекция 12, (2.3): s = √s²ₑ.
    s = sqrt(ms_residual)
    result = []
    for j, value in enumerate(theta):
        # (2.2): sⱼ = s·√[(CᵀC)⁻¹]ⱼⱼ. (2.1): Tⱼ = θⱼ / sⱼ.
        error = s * sqrt(normal_inverse[j][j])
        t_value = value / error
        # Двусторонняя вероятность для t-критерия Стьюдента.
        x = df_residual / (df_residual + t_value ** 2)
        p_value = regularized_beta(x, df_residual / 2, 0.5)
        result.append((value, error, t_value, p_value))
    return result


def regression_analysis(anova):
    """Возвращает R², скорректированный R², R и стандартную ошибку s."""
    # Лекция 12, (3.1): R² = 1 − Sₑ/Sᵧ.
    r2 = 1 - anova['residual'] / anova['total']
    # (3.2): R²_adj = 1 − s²ₑ/s²ᵧ; (3.3)–(3.4): R = √R², s = √s²ₑ.
    adjusted_r2 = 1 - anova['ms_residual'] / anova['ms_total']
    return r2, adjusted_r2, sqrt(r2), sqrt(anova['ms_residual'])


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

    # Формула (2.9) лекции 11: theta_МНК = (CᵀC)⁻¹ · Cᵀ · y.
    # normal_matrix = CᵀC, right_side = Cᵀy.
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


def fit_model(data, names):
    responses = data['y']
    model = least_squares(len(names), [data[name] for name in names], responses)
    theta = model['theta']
    fitted = multiply_matrix_vector(model['design'], theta)
    anova = variance_analysis(responses, fitted, len(names))
    coefficients = coefficient_analysis(theta, model['normal_inverse'],
                                        anova['ms_residual'], anova['df_residual'])
    quality = regression_analysis(anova)
    return anova, coefficients, quality


def print_equation(names, coefficients):
    equation = f'ŷ = {coefficients[0][0]:.6f}'
    for name, row in zip(names, coefficients[1:]):
        equation += f' {row[0]:+.6f}·{name}'
    print(equation)


def print_correlations(matrix):
    print('\n2. МАТРИЦА ПАРНЫХ КОРРЕЛЯЦИЙ')
    print(' ' * 6 + ''.join(f'{name:>10}' for name in matrix))
    for name, row in matrix.items():
        print(f'{name:<6}' + ''.join(f'{value:10.6f}' for value in row.values()))

    strong_pairs = [
        f'{x}–{y}: {matrix[x][y]:+.6f}'
        for i, x in enumerate(FACTORS) for y in FACTORS[i + 1:]
        if abs(matrix[x][y]) > COLLINEARITY_LIMIT
    ]
    if strong_pairs:
        print('Есть признаки мультиколлинеарности (|r| > 0,7):')
        print(', '.join(strong_pairs))
    else:
        print('По парным корреляциям признаков мультиколлинеарности нет.')


def print_model_analysis(names, anova, coefficients, quality):
    print_equation(names, coefficients)
    print('\nДисперсионный анализ')
    print(f"{'Сумма квадратов':<16}{'df':>4}{'SS':>14}{'MS':>14}{'F':>12}{'p(F)':>14}")
    print(f"{'Факторная':<16}{anova['df_factor']:4d}{anova['explained']:14.3f}"
          f"{anova['ms_factor']:14.3f}{anova['f']:12.6f}{anova['p']:14.8g}")
    print(f"{'Остаточная':<16}{anova['df_residual']:4d}"
          f"{anova['residual']:14.3f}{anova['ms_residual']:14.3f}")
    print(f"{'Общая':<16}{anova['df_total']:4d}{anova['total']:14.3f}")

    print('\nЗначимость коэффициентов')
    print(f"{'Член':<8}{'θ':>14}{'s(θ)':>14}{'t':>12}{'p':>14}{'p*':>7}")
    for name, (value, error, t_value, p_value) in zip(('θ₀', *names), coefficients):
        print(f'{name:<8}{value:14.6f}{error:14.6f}{t_value:12.6f}'
              f'{p_value:14.8g}{p_value:7.1f}')
    r2, adjusted_r2, r, error = quality
    print(f'\nR² = {r2:.6f}    R²adj = {adjusted_r2:.6f}    '
          f'R = {r:.6f}    s = {error:.6f}')


def main():
    data = load_data()
    print('ЛАБОРАТОРНАЯ РАБОТА 6.2. МНОЖЕСТВЕННАЯ РЕГРЕССИЯ')
    print(f"Статистика РФ за 2011–2021 годы. Наблюдений: {len(data['y'])}")
    print('\n1. ИСХОДНАЯ МОДЕЛЬ ПО ШЕСТИ ФАКТОРАМ')
    _, coefficients, _ = fit_model(data, FACTORS)
    print_equation(FACTORS, coefficients)

    matrix = correlation_matrix(data)
    print_correlations(matrix)
    names = [name for name in FACTORS if abs(matrix[name]['y']) >= MIN_CORRELATION]
    excluded = [name for name in FACTORS if name not in names]
    print('По |r(xⱼ, y)| < 0,5 исключены:', ', '.join(excluded) or 'нет')
    print('Остались:', ', '.join(names) or 'нет')

    print('\n3–4. АНАЛИЗ МОДЕЛИ И ШАГОВОЕ ИСКЛЮЧЕНИЕ ФАКТОРОВ')
    print('p* — p-значение, округлённое до десятых для сравнения с α = 0,1.')
    step = 1
    while names:
        anova, coefficients, quality = fit_model(data, names)
        print(f'\nШаг {step}. Факторы: {", ".join(names)}')
        print_model_analysis(names, anova, coefficients, quality)

        # Удаляем факторы. Свободный член θ₀ в отборе не участвует.
        worst_name, worst_p = max(
            ((name, row[3]) for name, row in zip(names, coefficients[1:])),
            key=lambda item: item[1],
        )
        if round(worst_p, 1) <= ALPHA:
            print('\nИтог: у всех оставшихся факторов p* ≤ 0,1.')
            print_equation(names, coefficients)
            break
        print(f'\nИсключаем {worst_name}: его p = {worst_p:.8g} '
              f'(p* = {worst_p:.1f}) — наибольшее среди факторов.')
        names.remove(worst_name)
        step += 1
    else:
        print('После отбора не осталось факторов, удовлетворяющих условию.')


if __name__ == '__main__':
    main()
