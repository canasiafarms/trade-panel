"""AP1 (reports/strategies-2026-12-03/12-prereg-AP1-v1.0.md): зоны Z1, точки Т1–Т3, признаки A1–A8 на 15m. Без исходов.

Договорённости реализации (текст записи не меняют, уточняют):
- ATR(1h) = Wilder 14 по часовым барам, собранным из 15m; «на закрытии бара i» — по последнему закрытому часу к закрытию i;
  «до бара Т2» — по последнему часу, закрытому к открытию бара Т2.
- 4h-бары собраны из 15m по сетке UTC; свинг 4h строгий: минимум ниже трёх слева и трёх справа; зона живёт с открытия
  4h-бара k+4 (подтверждение) до первого касания, не дольше 30 суток.
- Взвод: закрытие 15m выше L + 2 ATR(1h). Т1 — первое закрытие ниже L + 1 ATR(1h) после последнего взвода. Повторный
  взвод сбрасывает Т1. Если между последним взводом и Т2 нет такого закрытия, Т1 нет (ветка B3 без сделки).
- Касание без взвода после подтверждения = зона снята без подхода, событием не считается (печатается отдельно).
"""
import os
import numpy as np, pandas as pd
from numba import njit

M15, H, H4, D = 900_000, 3_600_000, 14_400_000, 86_400_000
CLOSED = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)


def wilder(x, n=14):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


def agg(ts, o, h, l, c, step):
    g = ts // step
    df = pd.DataFrame(dict(g=g, o=o, h=h, l=l, c=c))
    a = df.groupby("g").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("o", "size"))
    return a.index.to_numpy() * step, a.o.to_numpy(), a.h.to_numpy(), a.l.to_numpy(), a.c.to_numpy(), a.n.to_numpy()


def atr_at_close(ts, o, h, l, c):
    """ATR(1h) абсолютный на закрытии каждого 15m-бара (последний час, закрытый к закрытию бара)."""
    ht, ho, hh, hl, hc, hn = agg(ts, o, h, l, c, H)
    pc = np.r_[np.nan, hc[:-1]]
    tr = np.nanmax(np.c_[hh - hl, np.abs(hh - pc), np.abs(hl - pc)], axis=1)
    tr[0] = hh[0] - hl[0]
    a = wilder(tr)
    close_t = ts + M15
    k = np.searchsorted(ht + H, close_t, side="right") - 1   # последний час с концом <= закрытия бара
    out = np.where(k >= 0, a[np.maximum(k, 0)], np.nan)
    return out


def swings_4h(ts, o, h, l, c):
    t4, o4, h4, l4, c4, n4 = agg(ts, o, h, l, c, H4)
    m = len(t4)
    lo, hi = [], []
    for k in range(3, m - 3):
        if l4[k] < min(l4[k - 3:k].min(), l4[k + 1:k + 4].min()):
            lo.append((l4[k], t4[k], t4[k + 3] + H4))
        if h4[k] > max(h4[k - 3:k].max(), h4[k + 1:k + 4].max()):
            hi.append((h4[k], t4[k], t4[k + 3] + H4))
    return lo, hi


@njit(cache=True)
def scan(ts, h, l, c, atrc, lvl, s0, side, life_ms):
    """По каждой зоне: индекс касания Т2 (−1 нет), последний взвод, Т1, причина конца (1 касание, 2 истекла, 3 конец данных)."""
    nz = len(lvl)
    n = len(ts)
    T2 = np.full(nz, -1, np.int64)
    ARM = np.full(nz, -1, np.int64)
    T1 = np.full(nz, -1, np.int64)
    END = np.zeros(nz, np.int8)
    for z in range(nz):
        L = lvl[z]
        i = s0[z]
        if i < 0:
            END[z] = 3
            continue
        exp = ts[i] + life_ms
        arm = -1
        t1 = -1
        END[z] = 3
        while i < n:
            if ts[i] >= exp:
                END[z] = 2
                break
            if not np.isnan(l[i]):
                touched = (l[i] < L) if side == 1 else (h[i] > L)
                if touched:
                    T2[z] = i
                    END[z] = 1
                    break
                a = atrc[i]
                if not np.isnan(a):
                    if (side == 1 and c[i] > L + 2 * a) or (side == -1 and c[i] < L - 2 * a):
                        arm = i
                        t1 = -1
                    elif arm >= 0 and t1 < 0 and ((side == 1 and c[i] < L + a) or (side == -1 and c[i] > L - a)):
                        t1 = i
            i += 1
        ARM[z] = arm
        T1[z] = t1 if arm >= 0 else -1
    return T2, ARM, T1, END


def load15(sym, parq="/home/user/data/parquet"):
    import sys
    sys.path.insert(0, "/home/user/trade-panel")
    from panel.features import cut_frozen
    k = pd.read_parquet(os.path.join(parq, "klines15", f"{sym}.parquet"), columns=["ts", "o", "h", "l", "c", "v", "qv"])
    k = cut_frozen(k).sort_values("ts").drop_duplicates("ts")
    assert (k.ts < CLOSED).all(), f"{sym}: в открытых данных бар закрытого периода — расчёт остановлен"
    ts = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + M15, M15, dtype=np.int64)
    g = k.set_index("ts").reindex(ts)
    return ts, *(g[x].to_numpy(float) for x in ("o", "h", "l", "c", "v"))
