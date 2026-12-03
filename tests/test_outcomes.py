"""Ручные пути цены для тройного барьера: цель, стоп, гэп за стоп, касание обоих в одном баре, время,
цензура, делистинг, funding, издержки."""
import numpy as np
from panel import nb, config as C

KS = np.array([1.0]); RS = np.array([2.0]); HS = np.array([3], np.int64)
FIN = C.FEE_TAKER + C.SLIPPAGE


def run(o, h, l, c, atr=0.01, fcum=None, n_valid=None, delisted=False):
    n = len(o)
    o, h, l, c = (np.array(x, float) for x in (o, h, l, c))
    fcum = np.zeros(n) if fcum is None else np.array(fcum, float)
    R, code = nb.tb_kernel(o, h, l, c, np.full(n, atr), fcum, n if n_valid is None else n_valid, delisted,
                           KS, RS, HS, FIN, FIN, C.FEE_MAKER, FIN)
    return R[0], code[0]   # строка 0: вход по open бара 1; столбцы: [L, S]


def test_target_long():
    # вход 100, стоп 99, цель 102: бар 2 доходит до 102.5
    R, code = run([100, 100, 101, 101], [100, 100.5, 102.5, 101], [100, 99.5, 100.5, 100], [100, 100.2, 102, 101])
    assert code[0] == 1
    assert abs(R[0] - (0.02 - FIN - C.FEE_MAKER) / 0.01) < 1e-6


def test_stop_gap_short():
    # шорт: стоп 101; бар 2 открывается гэпом 103 -> выход по 103
    R, code = run([100, 100, 103, 103], [100, 100.5, 103.5, 104], [100, 99.6, 102.8, 102], [100, 100, 103, 103])
    assert code[1] == -1
    assert abs(R[1] - (-0.03 - 2 * FIN) / 0.01) < 1e-6


def test_both_same_bar_is_stop():
    R, code = run([100, 100, 100, 100], [100, 102.5, 100, 100], [100, 98.5, 100, 100], [100, 100, 100, 100])
    assert code[0] == -2 and R[0] < -1


def test_time_exit_and_funding():
    # без касаний 3 бара; лонг платит funding 0.001 (рассчитан к началу бара 3)
    o = [100, 100, 100.2, 100.1, 100]
    h = [100, 100.5, 100.5, 100.5, 100]
    l = [100, 99.5, 99.5, 99.5, 100]
    c = [100, 100.2, 100.1, 100.4, 100]
    R, code = run(o, h, l, c, fcum=[0, 0, 0, 0.001, 0.001])
    assert code[0] == 0 and code[1] == 0
    assert abs(R[0] - (0.004 - 2 * FIN - 0.001) / 0.01) < 1e-6
    assert abs(R[1] - (-0.004 - 2 * FIN + 0.001) / 0.01) < 1e-6


def test_censored_and_delisted():
    o = [100, 100, 100.2]
    h = [100, 100.5, 100.5]
    l = [100, 99.5, 99.5]
    c = [100, 100.2, 100.3]
    R, code = run(o, h, l, c)                    # окно 3 бара не помещается — нет исхода
    assert code[0] == -9 and np.isnan(R[0])
    R, code = run(o, h, l, c, delisted=True)     # делистинг: выход по последнему close
    assert code[0] == 2 and abs(R[0] - (0.003 - 2 * FIN) / 0.01) < 1e-6
