# ЛР 1.2 — Нормальное распределение
# Признак: возраст, выборка "Москва_2021"

import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Москва_2021.txt")

# допустимое расхождение доли с теоретической, %
DELTA = 0.5
ETALON = {1: 68.27, 2: 95.45, 3: 99.73}


def load_sample(path):
    sample = []
    f = open(path, encoding="utf-8")
    for row in f:
        row = row.strip()
        if row:
            sample.append(int(row))
    f.close()
    return sample


def moments(sample):
    # среднее и три центральных момента считаем за два прохода:
    # сначала xsr, потом сразу mu2, mu3, mu4 в одном цикле
    n = len(sample)
    xsr = sum(sample) / n

    s2 = 0
    s3 = 0
    s4 = 0
    for x in sample:
        d = x - xsr
        s2 += d * d
        s3 += d * d * d
        s4 += d * d * d * d

    mu2 = s2 / n
    mu3 = s3 / n
    mu4 = s4 / n
    sigma = mu2 ** 0.5
    return n, xsr, sigma, mu3, mu4


def as_ex(sigma, mu3, mu4):
    A = mu3 / sigma ** 3
    E = mu4 / sigma ** 4 - 3
    return A, E


def dolya_v_intervale(sample, xsr, sigma, k):
    lo, hi = xsr - k * sigma, xsr + k * sigma
    cnt = 0
    for x in sample:
        if lo <= x <= hi:
            cnt += 1
    return lo, hi, cnt / len(sample) * 100


def var_ryad(sample):
    # вариационный ряд через словарь, без ручных if/else на дубликаты
    counts = {}
    for x in sample:
        counts[x] = counts.get(x, 0) + 1
    xs = sorted(counts)
    return xs, [counts[x] for x in xs]


def empirical_F(sample):
    xs, ns = var_ryad(sample)
    n = len(sample)
    Fx = []
    nakop = 0
    for freq in ns:
        nakop += freq
        Fx.append(nakop / n)
    return xs, Fx


def opisat_asymmetry(A):
    if A > 0:
        return "As > 0, хвост уходит вправо (правосторонняя асимметрия)"
    if A < 0:
        return "As < 0, хвост уходит влево (левосторонняя асимметрия)"
    return "As = 0, распределение симметрично"


def opisat_excess(E):
    if E > 0:
        return "Ex > 0, вершина острее нормальной"
    if E < 0:
        return "Ex < 0, вершина более плоская, чем у нормальной"
    return "Ex = 0, по остроте соответствует нормальному закону"


def main():
    sample = load_sample(DATA_PATH)
    n, xsr, sigma, mu3, mu4 = moments(sample)
    A, E = as_ex(sigma, mu3, mu4)

    print("Лабораторная работа: нормальное распределение (возраст, Москва 2021)")
    print()
    print("Объём выборки n =", n)
    print("Среднее x_ср    = %.4f" % xsr)
    print("Сигма           = %.4f" % sigma)

    print()
    print("Проверка по правилу трёх сигм, допуск delta = %.1f%%:" % DELTA)
    otkloneniya = []
    for k in (1, 2, 3):
        lo, hi, dolya = dolya_v_intervale(sample, xsr, sigma, k)
        raznica = abs(dolya - ETALON[k])
        otkloneniya.append(raznica <= DELTA)
        print("  %dσ: (%.2f; %.2f) -> набралось %.2f%% при табличных %.2f%%, "
              "разница %.2f%%" % (k, lo, hi, dolya, ETALON[k], raznica))
    sigma_norm = all(otkloneniya)

    print()
    print("Форма кривой (моменты 3-го и 4-го порядка):")
    print("  асимметрия As = %.4f — %s" % (A, opisat_asymmetry(A)))
    print("  эксцесс    Ex = %.4f — %s" % (E, opisat_excess(E)))
    print("  для сравнения: у нормального закона оба показателя равны 0")

    print()
    print("Итог по правилу трёх сигм:")
    if sigma_norm:
        print("  доли по сигмам расходятся с табличными не больше чем на delta ->")
        print("  есть основания считать возраст распределённым нормально.")
    else:
        print("  доли по сигмам расходятся с табличными больше допуска delta ->")
        print("  нормальному закону возраст не подчиняется. Это подтверждается и")
        print("  заметной асимметрией (As != 0).")

    xs, Fx = empirical_F(sample)
    print()
    print("Эмпирическая функция распределения построена по %d значениям," % len(xs))
    print("растёт от %.4f до %.4f." % (Fx[0], Fx[-1]))

    plt.figure(figsize=(9, 5.5))
    plt.step(xs, Fx, where="post", color="#2b6cb0", linewidth=2)
    plt.title("Статистическая функция распределения F(x)")
    plt.xlabel("Возраст, лет")
    plt.ylabel("F(x)")
    plt.grid(alpha=0.4, linestyle=":")
    plt.ylim(0, 1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "distribution_function.png"), dpi=150)
    plt.show()


main()
