"""Событие «диапазон по Данику» (range-lexx-v1.1, ветка «диапазоны») как признаки часовой панели.

Детектор — panel/range_lexx.py (копия источника без изменений). Здесь только перевод его снимков в колонки:
на строке ts значение = состояние на закрытии бара ts (как у всех f_*). «Главный» диапазон — main_range():
самый свежий по t_form, при равенстве более узкий. Маркер контекста, не сигнал входа: на истории границы держат
не лучше плацебо, вход на возврате после издержек: лонг −0.22R, шорт −0.01R (reports/ranges-2026-12-02/).
"""
import numpy as np
from . import range_lexx as RL

VERSION = RL.VERSION

DOC = {
    "f_rng_status": "Диапазон по Данику (range-lexx-v1.1), главный на закрытии бара: 0 нет, 1 подозрение (2 объёмных касания), 2 подтверждён (реакция на повторном касании)",
    "f_rng_n_active": "Сколько диапазонов по Данику действует одновременно (вложенные/соседние)",
    "f_rng_pos": "Положение close в главном диапазоне: 0 = низ, 1 = верх (<0 или >1 — цена за границей, девиация)",
    "f_rng_width": "Ширина главного диапазона, доля от низа",
    "f_rng_age_h": "Часов с формирования главного диапазона",
    "f_rng_dist_bot_atr": "(close − низ) / ATR14 1h",
    "f_rng_dist_top_atr": "(верх − close) / ATR14 1h",
    "f_rng_vr_bot": "Объём бара нижней границы, x среднего за 20",
    "f_rng_vr_top": "Объём бара верхней границы, x среднего за 20",
    "f_rng_touch_bot": "Касаний низа (формирование = 1); каждое касание ослабляет границу, 4+ = «слабая»",
    "f_rng_touch_top": "Касаний верха (формирование = 1)",
    "f_rng_springs": "Спрингов (прокол низа с возвратом) в главном диапазоне к этому бару",
    "f_rng_upthrusts": "Аптрастов (прокол верха с возвратом) к этому бару",
    "f_rng_spring_no_top": "1 = после последнего спринга цена не ходила к верху (асимметрия ликвидности)",
    "f_rng_upthrust_no_bot": "1 = после последнего аптраста цена не ходила к низу",
    "f_rng_entry": "Возврат внутрь на этом баре: +1 спринг закрылся над низом, −1 аптраст под верхом, 0 нет (правило Даника; на истории после издержек ≤ 0)",
    "f_rng_break": "Выход из главного диапазона на этом баре (M=3 закрытия за границей): +1 вверх, −1 вниз, 0 нет",
}
COLS = list(DOC)


def _clean(h, l, c, v):
    """Пропуски сетки: цена = последний close, объём 0 (детектор не принимает NaN)."""
    c = c.copy()
    m = ~np.isfinite(c)
    if m.any():
        idx = np.where(~m, np.arange(len(c)), 0)
        np.maximum.accumulate(idx, out=idx)
        c = c[idx]
    h = np.where(np.isfinite(h), h, c)
    l = np.where(np.isfinite(l), l, c)
    v = np.nan_to_num(v)
    return h, l, c, v


def range_features(h, l, c, v, P=RL.DEFAULT):
    n = len(c)
    out = {k: np.full(n, np.nan, dtype=np.float32) for k in COLS}
    first = np.argmax(np.isfinite(c)) if np.isfinite(c).any() else n
    for k in ("f_rng_status", "f_rng_n_active", "f_rng_entry", "f_rng_break"):
        out[k][first:] = 0
    if n - first < 100:
        return out
    h, l, c, v = _clean(h[first:], l[first:], c[first:], v[first:])
    m = len(c)
    R = RL.detect(h, l, c, v, P)
    if not R:
        return out
    a = RL.atr(h, l, c)
    tol = P["touch_tol"]
    # число действующих: разностный массив по интервалам [t_form, t_end)
    nact = np.zeros(m + 1, np.int32)
    for r in R:
        e = r["t_end"] if r["t_end"] is not None else m
        nact[r["t_form"]] += 1
        nact[e] -= 1
    nact = np.cumsum(nact)[:m]
    # главный: перезапись по возрастанию ключа (t_form, −width) — на каждом баре остаётся максимальный ключ
    main = np.full(m, -1, np.int64)
    for i in sorted(range(len(R)), key=lambda i: (R[i]["t_form"], -R[i]["width"])):
        r = R[i]
        e = r["t_end"] if r["t_end"] is not None else m
        main[r["t_form"]:e] = i
    res = {k: np.full(m, np.nan, dtype=np.float32) for k in COLS}
    res["f_rng_status"][:] = 0
    res["f_rng_entry"][:] = 0
    res["f_rng_break"][:] = 0
    res["f_rng_n_active"][:] = nact
    for i, r in enumerate(R):
        bars = np.where(main == i)[0]
        if len(bars) == 0:
            continue
        bot, top = r["bot"], r["top"]
        ev = sorted(r["events"], key=lambda e: e["t"])
        evt = {}
        for e in ev:
            evt.setdefault(e["t"], []).append(e["kind"])
        # счётчики по времени (события до bars[0] тоже учитываются: главный мог смениться и вернуться)
        nb = nt = ns = nu = 0
        last_s = last_u = None
        rmax_s = -np.inf
        rmin_u = np.inf
        j = 0
        for t in range(r["t_form"], bars[-1] + 1):
            for kind in evt.get(t, ()):
                if kind == "touch_bot":
                    nb += 1
                elif kind == "touch_top":
                    nt += 1
                elif kind == "spring":
                    ns += 1
                    last_s, rmax_s = t, -np.inf
                elif kind == "upthrust":
                    nu += 1
                    last_u, rmin_u = t, np.inf
            if last_s is not None:
                rmax_s = max(rmax_s, h[t])
            if last_u is not None:
                rmin_u = min(rmin_u, l[t])
            if j < len(bars) and bars[j] == t:
                j += 1
                st = 2 if (r["t_confirm"] is not None and r["t_confirm"] <= t) else 1
                res["f_rng_status"][t] = st
                res["f_rng_pos"][t] = (c[t] - bot) / (top - bot)
                res["f_rng_width"][t] = r["width"]
                res["f_rng_age_h"][t] = t - r["t_form"]
                if np.isfinite(a[t]) and a[t] > 0:
                    res["f_rng_dist_bot_atr"][t] = (c[t] - bot) / a[t]
                    res["f_rng_dist_top_atr"][t] = (top - c[t]) / a[t]
                res["f_rng_vr_bot"][t] = r["vr_bot"]
                res["f_rng_vr_top"][t] = r["vr_top"]
                res["f_rng_touch_bot"][t] = 1 + nb
                res["f_rng_touch_top"][t] = 1 + nt
                res["f_rng_springs"][t] = ns
                res["f_rng_upthrusts"][t] = nu
                res["f_rng_spring_no_top"][t] = float(last_s is not None and rmax_s < top * (1 - tol))
                res["f_rng_upthrust_no_bot"][t] = float(last_u is not None and rmin_u > bot * (1 + tol))
                ks = evt.get(t, ())
                res["f_rng_entry"][t] = 1 if "spring" in ks else (-1 if "upthrust" in ks else 0)
        # выход из диапазона, который был главным на предыдущем баре
        te = r["t_end"]
        if te is not None and r["end_reason"] in ("break_up", "break_down") and te < m and main[te - 1] == i:
            res["f_rng_break"][te] = 1 if r["end_reason"] == "break_up" else -1
    for k in COLS:
        out[k][first:] = res[k]
    return out
