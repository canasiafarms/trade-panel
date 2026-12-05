"""Простой исполнитель сделок по 15-минутным барам (для RV1 и ST1).

Правила (записаны в 00-prereg §0 и разделах RV1/ST1):
- проверка начинается с бара j_from; касание стопа и цели в одном баре = стоп;
- гэп за стоп на открытии бара = выход по open (хуже стопа); гэп за цель = выход по цели (лимитка, не лучше);
- выход по времени — close последнего бара окна;
- издержки: рыночный вход и выход по стопу/времени — тейкер+проскальзывание, цель — мейкер (лимитка).
"""
import os
import numpy as np
from numba import njit

COST_SIDE = 0.0007
COST_MAKER = 0.0002
# База комиссии выхода. Штаб 05.12: одна база — цена входа (как в панели); прогоны недели 51 — с OWN_EXIT_FEE_BASE=entry.
# "" — как было до 05.12 (trade_R: от цены входа; ladder и SR1-b B2: от цены выхода); "entry" / "exit" — везде одинаково.
EXIT_BASE = os.environ.get("OWN_EXIT_FEE_BASE", "")
assert EXIT_BASE in ("", "entry", "exit"), "OWN_EXIT_FEE_BASE: entry или exit"


@njit(cache=True)
def run_trade(o, h, l, c, j_from, n_bars, d, entry, stop, target):
    """Возвращает (exit_px, j_exit, code): code 1 цель, −1 стоп, 0 время, 2 конец данных.
    target = nan → цели нет."""
    n = len(c)
    j_end = min(n, j_from + n_bars)
    for j in range(j_from, j_end):
        if d == 1:
            if o[j] <= stop:
                return o[j], j, -1
            if l[j] <= stop:
                return stop, j, -1
            if not np.isnan(target) and h[j] >= target:
                return target, j, 1
        else:
            if o[j] >= stop:
                return o[j], j, -1
            if h[j] >= stop:
                return stop, j, -1
            if not np.isnan(target) and l[j] <= target:
                return target, j, 1
    if j_end <= j_from:
        return np.nan, j_from, 2
    if j_end == n and j_from + n_bars > n:
        return c[n - 1], n - 1, 2
    return c[j_end - 1], j_end - 1, 0


def trade_R(d, entry, stop, exit_px, code, fund_sum=0.0, market_entry=True):
    """R до и после издержек. fund_sum — сумма ставок funding за удержание (лонг платит)."""
    risk = abs(entry - stop) / entry
    if not risk > 0:
        return np.nan, np.nan, np.nan
    gross = d * (exit_px / entry - 1)
    c_in = COST_SIDE if market_entry else COST_MAKER
    c_out = (COST_MAKER if code == 1 else COST_SIDE) * (exit_px / entry if EXIT_BASE == "exit" else 1.0)
    cost = c_in + c_out
    net = gross - cost - d * fund_sum
    return gross / risk, net / risk, cost / risk


@njit(cache=True)
def atr(h, l, c, n=14):
    m = len(c)
    tr = np.empty(m)
    tr[0] = h[0] - l[0]
    for i in range(1, m):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    out = np.full(m, np.nan)
    s = 0.0
    for i in range(m):
        s += tr[i]
        if i >= n:
            s -= tr[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out


@njit(cache=True)
def sma(x, n=20):
    m = len(x)
    out = np.full(m, np.nan)
    s = 0.0
    for i in range(m):
        s += x[i]
        if i >= n:
            s -= x[i - n]
        if i >= n - 1:
            out[i] = s / n
    return out
