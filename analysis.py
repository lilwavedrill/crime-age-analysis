# Лабораторная работа №1. Статистические ряды распределения
# Данные: возраст лиц, совершивших преступления в г. Москве в 2021 г.
#
# Программа строит два ряда распределения — дискретный и интервальный,
# считает для каждого набор статистических характеристик
# и рисует полигон и гистограмму частот.

import math
import os

import matplotlib.pyplot as plt

K = 7            # число групп по условию задачи
V_PRED = 33.3    # граница однородности совокупности, %

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "Москва_2021.txt")


# ---------- подготовка данных ----------

def load(path):
    """Читает файл с данными. Каждое число в файле — возраст одного человека.
    Возвращает список всех значений в том порядке, как они лежат в файле."""
    with open(path, encoding="utf-8") as f:
        return [int(s) for s in f.read().split()]


def discrete(data):
    """Строит ДИСКРЕТНЫЙ ряд: каждое отдельное значение признака и его частота.
    Считаем в словаре, сколько раз встретился каждый возраст,
    затем сортируем варианты по возрастанию.
    Возвращает (x, n): x — варианты, n — частоты."""
    freq = {}
    for v in data:
        freq[v] = freq.get(v, 0) + 1
    x = sorted(freq)
    return x, [freq[v] for v in x]


def interval(data, k):
    """Строит ИНТЕРВАЛЬНЫЙ ряд: k групп с равными интервалами.

    Шаг считается по размаху: h = (Xmax - Xmin) / k и округляется
    В БОЛЬШУЮ сторону. Вверх — потому что при округлении вниз суммарная
    длина интервалов оказалась бы меньше размаха (7*8 = 56 < 59)
    и крайние значения не попали бы ни в один интервал.

    Границы получаем накоплением: Xmin, Xmin + h, Xmin + 2h, ...
    Интервалы полуоткрытые [a; b): нижняя граница входит, верхняя нет,
    поэтому значение, равное границе, уходит в следующую группу.
    Верхняя граница последнего интервала входит в него,
    чтобы максимум не потерялся.

    Для расчётов берём середины интервалов x = (a + b) / 2 — после
    группировки конкретные значения внутри интервала уже не видны.

    Возвращает (edges, mid, f, h): границы, середины, частоты и шаг."""
    lo, hi = min(data), max(data)
    h = math.ceil((hi - lo) / k)
    edges = [lo + i * h for i in range(k + 1)]
    f = [0] * k
    for v in data:
        for j in range(k):
            if edges[j] <= v < edges[j + 1]:
                f[j] += 1
                break
        else:
            if v == edges[k]:
                f[k - 1] += 1
    mid = [(edges[i] + edges[i + 1]) / 2 for i in range(k)]
    return edges, mid, f, h


def nakopl(f):
    """Накопленные частоты S: к каждой частоте прибавляем все предыдущие.
    Нужны для поиска медианы."""
    res, s = [], 0
    for v in f:
        s += v
        res.append(s)
    return res


def chastosti(f):
    """Частости (относительные частоты) w = n / N в процентах.
    Показывают долю каждой группы. Сумма всех частостей = 100 %."""
    n = sum(f)
    return [v / n * 100 for v in f]


# ---------- статистические характеристики ----------

def srednee(x, f):
    """СРЕДНЯЯ арифметическая взвешенная: Xср = сумма(x*n) / N.
    Взвешенная — потому что каждая варианта учитывается столько раз,
    какова её частота. Для интервального ряда вместо x подставляются
    середины интервалов."""
    return sum(a * b for a, b in zip(x, f)) / sum(f)


def dispersia(x, f):
    """ДИСПЕРСИЯ: D = сумма((x - Xср)^2 * n) / N.
    Средний квадрат отклонений от средней, мера разброса значений.
    В квадрат возводим потому, что сумма простых отклонений
    от средней всегда равна нулю."""
    m = srednee(x, f)
    return sum((a - m) ** 2 * b for a, b in zip(x, f)) / sum(f)


def dispersia_proverka(x, f):
    """Та же дисперсия по второй формуле: D = M(x^2) - Xср^2.
    Служит проверкой: результат должен совпасть с dispersia()."""
    n = sum(f)
    return sum(a * a * b for a, b in zip(x, f)) / n - srednee(x, f) ** 2


def sko(x, f):
    """СРЕДНЕЕ КВАДРАТИЧЕСКОЕ ОТКЛОНЕНИЕ: s = корень из дисперсии.
    Та же мера разброса, но в единицах самого признака (в годах),
    поэтому её удобнее толковать, чем дисперсию."""
    return math.sqrt(dispersia(x, f))


def variacia(x, f):
    """КОЭФФИЦИЕНТ ВАРИАЦИИ: V = s / Xср * 100 %.
    Относительная мера разброса, по ней судят об однородности
    совокупности и сравнивают признаки с разными единицами измерения."""
    return sko(x, f) / srednee(x, f) * 100


def vyvod_odnorodnost(v):
    """Вывод по коэффициенту вариации: если V меньше порога —
    совокупность однородна и средняя типична, если больше — неоднородна."""
    if v < V_PRED:
        return "V < %.1f%%, совокупность однородна" % V_PRED
    return "V > %.1f%%, совокупность неоднородна" % V_PRED


def moda_disk(x, f):
    """МОДА дискретного ряда — варианта с наибольшей частотой.
    Ищется прямым перебором. Возвращает саму моду и её частоту."""
    i = f.index(max(f))
    return x[i], f[i]


def moda_int(edges, f, h):
    """МОДА интервального ряда.
    Сначала находим модальный интервал — с наибольшей частотой,
    затем уточняем значение внутри него:
        Mo = x0 + h * d1 / (d1 + d2),
    где d1 — разность частот модального и предыдущего интервалов,
    d2 — модального и следующего. Мода смещается в сторону
    того соседа, у которого частота больше."""
    i = f.index(max(f))
    d1 = f[i] - (f[i - 1] if i > 0 else 0)
    d2 = f[i] - (f[i + 1] if i < len(f) - 1 else 0)
    if d1 + d2 == 0:
        return edges[i] + h / 2, f[i], i
    return edges[i] + h * d1 / (d1 + d2), f[i], i


def mediana_disk(x, f):
    """МЕДИАНА дискретного ряда — значение, делящее ряд пополам.
    Накапливаем частоты и берём первую варианту, у которой
    накопленная частота превысила N/2. Если накопленная частота
    оказалась ровно равна N/2, берём полусумму двух соседних вариант."""
    n = sum(f)
    s = 0
    for i in range(len(x)):
        s += f[i]
        if s > n / 2:
            return x[i]
        if s == n / 2:
            return (x[i] + x[i + 1]) / 2
    return x[-1]


def mediana_int(edges, f, h):
    """МЕДИАНА интервального ряда.
    Медианный интервал — первый, где накопленная частота достигла N/2.
    Внутри него распределение считаем равномерным и доходим до середины:
        Me = x0 + h * (N/2 - S_пред) / n_Me."""
    n = sum(f)
    s = 0
    for i in range(len(f)):
        if s + f[i] >= n / 2:
            return edges[i] + h * (n / 2 - s) / f[i], i
        s += f[i]
    return edges[-1], len(f) - 1


def razmah(a, b):
    """РАЗМАХ вариации: R = Xmax - Xmin.
    Простейшая мера вариации, учитывает только два крайних значения."""
    return b - a


# ---------- вывод ----------

def out(s=""):
    print(s)


def zagolovok(nomer, text):
    """Заголовок раздела."""
    out()
    out("§ %s. %s" % (nomer, text))
    out("=" * 70)


def tablica(cols, rows, itogo=None):
    """Печать таблицы: ширина каждого столбца подбирается
    по самой длинной ячейке в нём."""
    w = [len(c) for c in cols]
    for r in rows:
        for i, c in enumerate(r):
            w[i] = max(w[i], len(str(c)))
    out("  " + "   ".join(cols[i].rjust(w[i]) for i in range(len(cols))))
    out("  " + "   ".join("-" * w[i] for i in range(len(cols))))
    for r in rows:
        out("  " + "   ".join(str(r[i]).rjust(w[i]) for i in range(len(cols))))
    if itogo:
        out("  " + "   ".join("-" * w[i] for i in range(len(cols))))
        out("  " + "   ".join(str(itogo[i]).rjust(w[i]) for i in range(len(cols))))


def pokazatel(name, znak, value):
    """Одна строка с названием характеристики, её обозначением и значением."""
    out("    %-32s %-4s = %s" % (name, znak, value))


def harakteristiki(x, f, mo, mo_n, me, xmin, xmax):
    """Печатает все статистические характеристики ряда по пункту 2 задания."""
    v = variacia(x, f)
    pokazatel("Объём совокупности", "N", "%d" % sum(f))
    pokazatel("Средняя арифметическая", "Xср", "%.4f" % srednee(x, f))
    pokazatel("Дисперсия", "D", "%.4f" % dispersia(x, f))
    pokazatel("   проверка: M(x^2) - Xср^2", "D'", "%.4f" % dispersia_proverka(x, f))
    pokazatel("Среднее кв. отклонение", "s", "%.4f" % sko(x, f))
    pokazatel("Коэффициент вариации", "V", "%.2f %%" % v)
    out("      -> " + vyvod_odnorodnost(v))
    pokazatel("Мода", "Mo", "%.4f" % mo)
    pokazatel("   частота моды", "n", "%d" % mo_n)
    pokazatel("Медиана", "Me", "%.4f" % me)
    pokazatel("Максимальное значение", "Xmax", "%g" % xmax)
    pokazatel("Минимальное значение", "Xmin", "%g" % xmin)
    pokazatel("Размах вариации", "R", "%g" % razmah(xmin, xmax))


# ---------- графики ----------

def risunok_poligon(x, f, path):
    """ПОЛИГОН частот дискретного ряда — ломаная по точкам (x; n).
    Применяется для дискретного признака."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(x, f, color="#c0392b", linewidth=1.6, marker="o",
            markersize=4, markerfacecolor="white", markeredgewidth=1.2,
            label="частота n_i")
    ax.set_title("Рис. 1. Полигон частот (дискретный ряд)", fontsize=13, pad=14)
    ax.set_xlabel("Возраст, лет")
    ax.set_ylabel("Число преступлений, n_i")
    ax.set_xticks(range(x[0] // 5 * 5, x[-1] + 5, 5))
    ax.grid(True, linestyle=":", linewidth=0.8, color="#999999")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True)
    ax.margins(x=0.01)
    ax.set_ylim(0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def risunok_gistogramma(edges, f, h, path):
    """ГИСТОГРАММА частот интервального ряда — столбцы шириной в интервал,
    без промежутков между ними, так как признак непрерывный.
    Интервалы равные, поэтому высота столбца равна частоте
    (при неравных интервалах высотой была бы плотность n/h)."""
    centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(f))]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(centers, f, width=h, color="#5b8db8", edgecolor="#1f3f5c",
                  linewidth=1.1)
    for b, v in zip(bars, f):
        ax.annotate("%d" % v, (b.get_x() + b.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10)
    ax.set_title("Рис. 2. Гистограмма частот (интервальный ряд, %d групп)"
                 % len(f), fontsize=13, pad=14)
    ax.set_xlabel("Возраст, лет")
    ax.set_ylabel("Число преступлений, n_i")
    ax.set_xticks(edges)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8, color="#999999")
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(f) * 1.12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- основная часть ----------

def main():
    data = load(DATA)
    xmin, xmax = min(data), max(data)

    out("ЛАБОРАТОРНАЯ РАБОТА № 1")
    out("Статистические ряды распределения")
    out("Возраст лиц, совершивших преступления в г. Москве в 2021 г.")
    out("-" * 70)
    out("  наблюдений в выборке .... %d" % len(data))
    out("  диапазон значений ....... %d ... %d лет" % (xmin, xmax))

    # пункт 1 задания — дискретный ряд
    x, f = discrete(data)
    zagolovok("1.1", "Дискретный ряд распределения")
    out("  Различных вариант: %d" % len(x))
    out()
    w = chastosti(f)
    S = nakopl(f)
    tablica(["x_i", "n_i", "w_i, %", "S_i"],
            [[x[i], f[i], "%.2f" % w[i], S[i]] for i in range(len(x))],
            ["Итого", sum(f), "100.00", ""])

    # пункт 2 задания — характеристики дискретного ряда
    mo, mo_n = moda_disk(x, f)
    me = mediana_disk(x, f)
    zagolovok("1.2", "Характеристики дискретного ряда")
    harakteristiki(x, f, mo, mo_n, me, xmin, xmax)

    # пункт 1 задания — интервальный ряд, 7 групп с равными интервалами
    edges, mid, fi, h = interval(data, K)
    zagolovok("2.1", "Интервальный ряд распределения")
    out("  Размах    R = Xmax - Xmin = %d - %d = %d"
        % (xmax, xmin, xmax - xmin))
    out("  Шаг       h = ceil(R / k) = ceil(%d / %d) = ceil(%.4f) = %d"
        % (xmax - xmin, K, (xmax - xmin) / K, h))
    out("  Границы   Xmin + i*h, i = 0..%d: %s"
        % (K, ", ".join(str(b) for b in edges)))
    out()
    wi = chastosti(fi)
    Si = nakopl(fi)
    tablica(["№", "интервал", "x_i", "n_i", "w_i, %", "S_i"],
            [[i + 1, "%d - %d" % (edges[i], edges[i + 1]), "%.1f" % mid[i],
              fi[i], "%.2f" % wi[i], Si[i]] for i in range(len(fi))],
            ["", "Итого", "", sum(fi), "100.00", ""])

    imo, imo_n, imo_i = moda_int(edges, fi, h)
    ime, ime_i = mediana_int(edges, fi, h)
    out()
    out("  Модальный интервал  — № %d (%d - %d), наибольшая частота %d"
        % (imo_i + 1, edges[imo_i], edges[imo_i + 1], fi[imo_i]))
    out("  Медианный интервал  — № %d (%d - %d), первый где S >= N/2 = %.1f"
        % (ime_i + 1, edges[ime_i], edges[ime_i + 1], len(data) / 2))

    # пункт 2 задания — характеристики интервального ряда
    # для интервального ряда границами служат края крайних интервалов
    zagolovok("2.2", "Характеристики интервального ряда")
    harakteristiki(mid, fi, imo, imo_n, ime, edges[0], edges[-1])

    # пункт 3 задания — графики
    zagolovok("3", "Графическое изображение рядов")
    risunok_poligon(x, f, os.path.join(BASE, "рис1_полигон.png"))
    risunok_gistogramma(edges, fi, h, os.path.join(BASE, "рис2_гистограмма.png"))
    out("  Полигон частот ......... рис1_полигон.png")
    out("  Гистограмма частот ..... рис2_гистограмма.png")


main()
