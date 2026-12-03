"""Причинные расчёты для снимка (чистый numpy, без numba). Определения совпадают с panel/nb.py и paper/core.py:
пивот k+k, структура HH/HL, BOS по последнему подтверждённому непробитому свингу, неснятые свинги, POC, ATR.
Значение на баре i зависит только от баров <= i."""
import numpy as np


def pivots(h, l, k):
    n = len(h)
    ph = np.zeros(n, bool)
    pl = np.zeros(n, bool)
    for i in range(k, n - k):
        lh, rh = h[i - k:i], h[i + 1:i + k + 1]
        ll, rl = l[i - k:i], l[i + 1:i + k + 1]
        ph[i] = (lh <= h[i]).all() and (rh < h[i]).all()
        pl[i] = (ll >= l[i]).all() and (rl > l[i]).all()
    return ph, pl


def structure(h, l, k):
    """+1 HH+HL, -1 LH+LL, 0 иначе, nan — мало пивотов. На последнем баре (с учётом подтверждения k)."""
    ph, pl = pivots(h, l, k)
    n = len(h)
    hs = [h[j] for j in range(n - k) if ph[j]]
    ls = [l[j] for j in range(n - k) if pl[j]]
    if len(hs) < 2 or len(ls) < 2:
        return np.nan
    if hs[-1] > hs[-2] and ls[-1] > ls[-2]:
        return 1
    if hs[-1] < hs[-2] and ls[-1] < ls[-2]:
        return -1
    return 0


def bos(h, l, c, k):
    """Направление последнего BOS (+1/-1/0), сколько баров назад, уровень пробоя."""
    ph, pl = pivots(h, l, k)
    sh = sl = np.nan
    cur, ci, lvl = 0, -1, np.nan
    for i in range(len(c)):
        j = i - k
        if j >= 0:
            if ph[j]:
                sh = h[j]
            if pl[j]:
                sl = l[j]
        if not np.isnan(sh) and c[i] > sh:
            cur, ci, lvl, sh = 1, i, sh, np.nan
        elif not np.isnan(sl) and c[i] < sl:
            cur, ci, lvl, sl = -1, i, sl, np.nan
    return cur, (len(c) - 1 - ci) if ci >= 0 else None, lvl


def unswept(h, l, k, max_age, last_c, n_out=3):
    """Неснятые подтверждённые свинги выше и ниже последней цены (ближние первыми).
    Свинг снят, если после него хай (лой) любого бара прошёл уровень."""
    ph, pl = pivots(h, l, k)
    n = len(h)
    up, dn = [], []
    for j in range(max(0, n - max_age), n - k):
        if ph[j] and h[j] > last_c and not (h[j + 1:] >= h[j]).any():
            up.append((h[j], n - 1 - j))
        if pl[j] and l[j] < last_c and not (l[j + 1:] <= l[j]).any():
            dn.append((l[j], n - 1 - j))
    up.sort(key=lambda x: x[0])
    dn.sort(key=lambda x: -x[0])
    return up[:n_out], dn[:n_out]


def atr(h, l, c, n=14):
    tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
    if len(tr) < n:
        return np.nan
    return float(tr[-n:].mean())


def poc(h, l, c, qv, bins=40):
    lo, hi = np.nanmin(l), np.nanmax(h)
    if not hi > lo:
        return np.nan
    acc = np.zeros(bins)
    w = (hi - lo) / bins
    tp = (h + l + c) / 3
    b = np.clip(((tp - lo) / w).astype(int), 0, bins - 1)
    np.add.at(acc, b, qv)
    return float(lo + (acc.argmax() + 0.5) * w)


def ema(x, n):
    a = 2 / (n + 1)
    out = np.empty(len(x))
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out
