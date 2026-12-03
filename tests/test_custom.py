"""Ручные пути для tb_custom: цель, стоп, оба в одном баре, гэп за стоп, время, стоп не с той стороны, шорт, funding."""
import numpy as np
from panel import nb

FI, FS, FT, FX = 0.0007, 0.0007, 0.0002, 0.0007


def run(o, h, l, c, side, sp, tp, hz, fcum=None, delisted=False):
    n = len(o)
    f = np.zeros(n) if fcum is None else np.asarray(fcum, float)
    A = [np.asarray(x, float) for x in (o, h, l, c)]
    return nb.tb_custom(*A, f, n, delisted, np.array([0]), np.array([side]), np.array([sp], float),
                        np.array([tp], float), np.array([hz]), FI, FS, FT, FX)


def test_target():
    R, G, CS, cd, tx, *_ = run([100, 101, 102], [101, 102, 106], [99.5, 100.5, 101], [101, 102, 105], 1, 98, 106, 10)
    assert cd[0] == 1 and tx[0] == 2 and np.isclose(R[0], (0.06 - FI - FT) / 0.02)


def test_stop_same_bar():
    R, G, CS, cd, tx, *_ = run([100, 100], [107, 101], [97, 99], [100, 100], 1, 98, 106, 10)
    assert cd[0] == -2 and np.isclose(R[0], (-0.02 - FI - FS) / 0.02)


def test_gap_through_stop():
    R, G, CS, cd, tx, *_ = run([100, 95], [100.5, 96], [99, 94], [100, 95], 1, 98, 106, 10)
    assert cd[0] == -1 and tx[0] == 1 and np.isclose(G[0], -0.05 / 0.02)


def test_time_and_wrong_side():
    R, G, CS, cd, tx, *_ = run([100, 100, 100], [101, 101, 101], [99, 99, 99], [100, 100, 100.5], 1, 98, 106, 3)
    assert cd[0] == 0 and np.isclose(G[0], 0.005 / 0.02)
    R, G, CS, cd, *_ = run([100, 100], [101, 101], [99, 99], [100, 100], 1, 101, 106, 3)
    assert cd[0] == -8 and np.isnan(R[0])


def test_short_with_funding():
    # шорт получает funding: fcum вырос на 0.001 к бару выхода -> +0.001 к доходности
    R, G, CS, cd, tx, *_ = run([100, 99, 97], [100.5, 99.5, 97.5], [99, 98, 93], [99, 98, 94], -1, 102, 94, 10,
                               fcum=[0, 0, 0.001])
    assert cd[0] == 1 and tx[0] == 2 and np.isclose(R[0], (0.06 - FI - FT + 0.001) / 0.02)
