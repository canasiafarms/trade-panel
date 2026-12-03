"""Свечи, фигуры Нисона и индикаторы Элдера как признаки панели (заявка ветки «Исчерпывающий разбор базы знаний», 03.12).

Определения и пороги — гипотезы из knowledge/books/nison.md §2–3 и brief/candles-basics.md; признак = форма бара,
контекст (зона, тренд, фаза) задаётся в проверке, не здесь. Всё по закрытым барам своего ТФ; на часовую строку
старшие ТФ переносятся последним закрытым баром (features.map_closed). Знак: +1 бычий, −1 медвежий, 0 нет.
Крипта 24/7: гэпов нет, поэтому завеса/просвет — без требования гэпа.
"""
import numpy as np, pandas as pd
from . import nb

DOC = {
    "clv": "доля закрытия в диапазоне бара (c−l)/(h−l): 1 = у хая",
    "body": "тело / диапазон бара",
    "lw": "нижняя тень / диапазон",
    "uw": "верхняя тень / диапазон",
    "rng_rel": "диапазон бара / средний диапазон 20 предыдущих баров",
    "vol_rel": "объём бара / SMA20 объёма предыдущих баров",
    "hammer": "+1 молот/повешенный по форме (нижняя тень ≥ 2 тел, верхняя ≤ 10% диапазона, тело ≥ 5%), −1 перевёрнутый молот/звезда (зеркально)",
    "engulf": "поглощение: тело бара накрывает тело предыдущего, цвета разные; знак = цвет текущего",
    "harami": "харами: тело внутри тела предыдущего (предыдущее ≥ среднего тела 20), цвета разные; знак = цвет текущего",
    "pierce": "+1 просвет в облаках, −1 завеса: предыдущее тело ≥ среднего, текущее закрылось за серединой его тела, но не за его open (без гэпа)",
    "doji": "1 = доджи: тело ≤ 10% диапазона",
    "tweezer": "+1 пинцет-основание (лои двух баров в пределах 0.1·ATR14), −1 пинцет-вершина (хаи)",
    "maru": "марубозу/belt-hold: тело ≥ 90% диапазона; знак = цвет",
    "sfp": "+1 прокол лоя 20 баров с закрытием обратно выше, −1 прокол хая с закрытием ниже (spring/upthrust)",
    "newlo": "1 = лой бара ниже минимума 20 предыдущих баров (для SMT и проколов)",
    "newhi": "1 = хай бара выше максимума 20 предыдущих баров",
    "impulse": "Impulse Элдера: +1 EMA13 и MACD-гистограмма (12,26,9) растут, −1 обе падают, 0 иначе",
    "macdh": "MACD-гистограмма (12,26,9) / close",
    "div_macd": "дивергенция MACD-гистограммы (Элдер, формальная: гистограмма пересекла 0 между вершинами), подтверждённые свинги k=2; держится 10 баров после подтверждения: −1 медвежья, +1 бычья",
    "div_rsi": "дивергенция RSI14 по подтверждённым свингам k=2; держится 10 баров: −1 медвежья, +1 бычья",
    "fi_pull": "+1 Force Index(2) < 0 при растущей EMA22 (откат в росте, Элдер), −1 FI(2) > 0 при падающей EMA22",
}
INT_COLS = {"newlo", "newhi", "hammer", "engulf", "harami", "pierce", "doji", "tweezer", "maru", "sfp", "impulse", "div_macd", "div_rsi", "fi_pull"}
HOLD = 10


def _ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False, ignore_na=True).mean().to_numpy()


def _rsi(c, n=14):
    d = np.diff(c, prepend=np.nan)
    up = pd.Series(np.where(d > 0, d, 0.0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = pd.Series(np.where(d < 0, -d, 0.0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn)).to_numpy()


def _div(h, l, ind, k=2, zero_cross=False):
    """Событие на баре подтверждения второго свинга (p + k), держится HOLD баров."""
    n = len(h)
    ev = np.zeros(n, np.int8)
    ph, pl = nb.pivots(h, l, k)
    for kind in ("hi", "lo"):
        idx = np.where(ph if kind == "hi" else pl)[0]
        prev = None
        for p in idx:
            if not np.isfinite(ind[p]):
                continue
            if prev is not None:
                if kind == "hi" and h[p] > h[prev] and ind[p] < ind[prev]:
                    ok = (not zero_cross) or (np.nanmin(ind[prev:p + 1]) < 0 < ind[prev])
                    if ok and p + k < n:
                        ev[p + k] = -1
                if kind == "lo" and l[p] < l[prev] and ind[p] > ind[prev]:
                    ok = (not zero_cross) or (np.nanmax(ind[prev:p + 1]) > 0 > ind[prev])
                    if ok and p + k < n:
                        ev[p + k] = 1
            prev = p
    out = np.zeros(n, np.int8)
    last, sg = -10 ** 9, 0
    for t in range(n):
        if ev[t] != 0:
            last, sg = t, ev[t]
        out[t] = sg if t - last < HOLD else 0
    return out


def candle_feats(o, h, l, c, v):
    n = len(c)
    rng = h - l
    with np.errstate(invalid="ignore", divide="ignore"):
        r_ = np.where(rng > 0, rng, np.nan)
        body = np.abs(c - o)
        top, bot = np.maximum(o, c), np.minimum(o, c)
        F = {"clv": (c - l) / r_, "body": body / r_, "lw": (bot - l) / r_, "uw": (h - top) / r_}
        mr = pd.Series(rng).shift(1).rolling(20, min_periods=15).mean().to_numpy()
        F["rng_rel"] = rng / mr
        mv = pd.Series(v).shift(1).rolling(20, min_periods=15).mean().to_numpy()
        F["vol_rel"] = v / np.where(mv > 0, mv, np.nan)
        col = np.sign(c - o)
        b_, lw, uw = F["body"], F["lw"], F["uw"]
        ham = (lw >= 2 * b_) & (uw <= 0.1) & (b_ >= 0.05)
        inv = (uw >= 2 * b_) & (lw <= 0.1) & (b_ >= 0.05)
        F["hammer"] = np.where(ham, 1, np.where(inv, -1, 0))
        po, pc_, pt, pb = (np.r_[np.nan, x[:-1]] for x in (o, c, top, bot))
        pcol = np.sign(pc_ - po)
        pbody = np.abs(pc_ - po)
        mb = pd.Series(body).shift(1).rolling(20, min_periods=15).mean().to_numpy()
        eng = (col != 0) & (pcol == -col) & (top >= pt) & (bot <= pb) & (body > pbody)
        F["engulf"] = np.where(eng, col, 0)
        har = (col != 0) & (pcol == -col) & (top <= pt) & (bot >= pb) & (body < pbody) & (pbody >= mb)
        F["harami"] = np.where(har, col, 0)
        mid = (po + pc_) / 2
        pier = (pcol == -1) & (col == 1) & (pbody >= mb) & (c > mid) & (c < po)
        dark = (pcol == 1) & (col == -1) & (pbody >= mb) & (c < mid) & (c > po)
        F["pierce"] = np.where(pier, 1, np.where(dark, -1, 0))
        F["doji"] = (b_ <= 0.1).astype(int)
        a14 = pd.Series(np.maximum(rng, np.abs(h - np.r_[np.nan, c[:-1]]))).ewm(alpha=1 / 14, min_periods=14).mean().to_numpy()
        pl_, ph_ = np.r_[np.nan, l[:-1]], np.r_[np.nan, h[:-1]]
        F["tweezer"] = np.where(np.abs(l - pl_) <= 0.1 * a14, 1, np.where(np.abs(h - ph_) <= 0.1 * a14, -1, 0))
        F["maru"] = np.where(b_ >= 0.9, col, 0)
        lo20 = pd.Series(l).shift(1).rolling(20, min_periods=20).min().to_numpy()
        hi20 = pd.Series(h).shift(1).rolling(20, min_periods=20).max().to_numpy()
        F["newlo"] = (l < lo20).astype(int)
        F["newhi"] = (h > hi20).astype(int)
        F["sfp"] = np.where((l < lo20) & (c > lo20), 1, np.where((h > hi20) & (c < hi20), -1, 0))
        e13 = _ema(c, 13)
        macd = _ema(c, 12) - _ema(c, 26)
        hist = macd - _ema(macd, 9)
        de, dh = np.diff(e13, prepend=np.nan), np.diff(hist, prepend=np.nan)
        F["impulse"] = np.where((de > 0) & (dh > 0), 1, np.where((de < 0) & (dh < 0), -1, 0))
        F["macdh"] = hist / c
        F["div_macd"] = _div(h, l, hist, zero_cross=True)
        F["div_rsi"] = _div(h, l, _rsi(c))
        fi2 = _ema(np.diff(c, prepend=np.nan) * v, 2)
        e22 = _ema(c, 22)
        d22 = np.diff(e22, prepend=np.nan)
        F["fi_pull"] = np.where((fi2 < 0) & (d22 > 0), 1, np.where((fi2 > 0) & (d22 < 0), -1, 0))
    bad = ~np.isfinite(c) | ~np.isfinite(h)
    for k in F:
        F[k] = np.asarray(F[k], float)
        F[k][bad] = np.nan
    return F
