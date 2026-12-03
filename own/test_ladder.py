"""Тесты лесенки на синтетическом пути (без данных)."""
import numpy as np
from own.ladder import parse_fills, ladder_trade

B = 900_000


class P:
    def __init__(self, o, h, l, c):
        self.o, self.h, self.l, self.c = map(lambda x: np.array(x, float), (o, h, l, c))
        self.t = np.arange(len(self.c), dtype=np.int64) * B + B      # t = закрытие бара? нет: метка бара i = (i+1)·B
    def fund(self, a, b):
        return 0.0


def path():
    # бар 0..9; лонг, ступени 100 и 98, стоп 95, цель 106
    o = [101, 101, 100, 99, 98.5, 99, 101, 103, 105, 105]
    h = [102, 101.5, 100.5, 99.5, 99, 101, 103, 105, 107, 106]
    l = [100.5, 100, 99, 97.5, 98, 98.5, 100.5, 102.5, 104.5, 104]
    c = [101, 100.2, 99.2, 98.2, 98.7, 100.8, 102.8, 104.8, 105.5, 105]
    return P(o, h, l, c)


def test_parse():
    s = "100.0x0.5@%d:100.0;98.0x0.5@cancel:%d" % (2 * B, 5 * B)
    st = parse_fills(s)
    assert st[0]["filled"] and st[0]["t"] == 2 * B and st[0]["px"] == 100.0
    assert not st[1]["filled"] and st[1]["t"] == 5 * B


def test_two_steps_target():
    Y = path()
    # ступень 100 исполнена в баре 1 (метка закрытия = Y.t[2]), ступень 98 — в баре 3 (метка Y.t[4])
    st = parse_fills("100.0x0.5@%d:100.0;98.0x0.5@%d:98.0" % (Y.t[2], Y.t[4]))
    r = ladder_trade(Y, 1, st, 95.0, 106.0, 50, 0.0, 0.0)
    assert r["bad"] is None and r["code"] == 1 and r["j_exit"] == 8 and r["n_filled"] == 2
    exp = (0.5 * 6 + 0.5 * 8) / (0.5 * 5 + 0.5 * 3)
    assert abs(r["R_g"] - exp) < 1e-9


def test_later_fill_dropped_after_exit():
    Y = path()
    st = parse_fills("100.0x0.5@%d:100.0;98.0x0.5@%d:98.0" % (Y.t[2], Y.t[4]))
    r = ladder_trade(Y, 1, st, 99.6, 106.0, 50, 0.0, 0.0)     # стоп 99.6: бар 2 (l 99) — выход до второй ступени
    assert r["code"] == -1 and r["j_exit"] == 2 and r["n_filled"] == 1


def test_stop_in_fill_bar_counts_target_not():
    Y = path()
    # ступень 98 исполнена в баре 3 (l 97.5); стоп 97.6 касается в этом же баре → стоп
    st = parse_fills("98.0x1@%d:98.0" % Y.t[4])
    r = ladder_trade(Y, 1, st, 97.6, 99.0, 50, 0.0, 0.0)
    assert r["code"] == -1 and r["j_exit"] == 3
    # цель 99.4 в баре исполнения (h 99.5) не считается; в следующем баре 4 h 99 < 99.4, в баре 5 h 101 → цель
    r = ladder_trade(Y, 1, st, 90.0, 99.4, 50, 0.0, 0.0)
    assert r["code"] == 1 and r["j_exit"] == 5


def test_price_outside_bar_rejected():
    Y = path()
    st = parse_fills("97.0x1@%d:97.0" % Y.t[3])                # бар 2: l 99 > 97
    assert ladder_trade(Y, 1, st, 90.0, 110.0, 50, 0.0, 0.0)["bad"] == "price_outside_bar"


def test_unfilled_none():
    Y = path()
    assert ladder_trade(Y, 1, parse_fills("90.0x1@cancel:%d" % Y.t[5]), 85.0, 110.0, 50, 0.0, 0.0) is None


def test_placebo_costs():
    """Плацебо: случайный путь без сноса → средний R_net ≈ −издержки/риск."""
    rng = np.random.default_rng(0)
    tot, n = 0.0, 3000
    for _ in range(n):
        r_ = rng.normal(0, 0.003, 400)
        c = 100 * np.exp(np.cumsum(r_))
        o = np.r_[100, c[:-1]]
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, 400)))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, 400)))
        Y = P(o, h, l, c)
        px = float(np.clip(c[10], l[10], h[10]))
        st = parse_fills("%fx1@%d:%f" % (px, Y.t[11], px))
        r = ladder_trade(Y, 1, st, px * 0.97, px * 1.06, 300, 0.0007, 0.0002)
        tot += r["R_net"]
    m = tot / n
    assert -0.3 < m < 0.1, m


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
