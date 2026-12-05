"""SR1-c: детектор диапазона по Данику в двух вариантах границ — «фрактал» (high/low якорного бара, как в
panel/range_lexx.py v1.1) и «тело» (верх = max(open, close), низ = min(open, close) якорного бара).

detect_var() — копия range_lexx.detect с одним отличием: после выбора пары якорей A/B уровни bot/top берутся по
выбранному варианту; все проверки после этого (ширина, цена внутри на t_form, дубли, жизнь: касания, спринги/аптрасты,
выход по M = 3 закрытиям) идут от этих уровней без изменений. Поиск якорей (свинги по high/low, объём, реакция) и
условие «между A и B цена не уходит за A» — как в источнике (по high/low). При bound="wick" результат обязан совпасть
с range_lexx.detect (проверка в pre).

Часовые свечи — из 15m панели (open первого, high max, low min, close последнего, объём v сумма), сетка без дыр,
пропуски как в panel/rng._clean. Вход на возврате — событие spring/upthrust главного диапазона на баре t (правило
panel/rng.range_features: главный = наибольший (t_form, −width) среди действующих).
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/user/tp-main")
from panel import range_lexx as RL          # noqa: E402

H = 3_600_000
KL15 = "/mnt/project-files/data/panel/klines15"


def hourly(sym):
    k = pd.read_parquet(f"{KL15}/{sym}.parquet", columns=["ts", "o", "h", "l", "c", "v"])
    k = k.sort_values("ts").drop_duplicates("ts")
    k["hts"] = k.ts // H * H
    g = k.groupby("hts").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"))
    grid = np.arange(g.index[0], g.index[-1] + H, H, dtype=np.int64)
    g = g.reindex(grid)
    g.index.name = "ts"
    return g


def clean(o, h, l, c, v):
    c = c.copy()
    m = ~np.isfinite(c)
    if m.any():
        idx = np.where(~m, np.arange(len(c)), 0)
        np.maximum.accumulate(idx, out=idx)
        c = c[idx]
    o = np.where(np.isfinite(o), o, c)
    h = np.where(np.isfinite(h), h, c)
    l = np.where(np.isfinite(l), l, c)
    v = np.nan_to_num(v)
    return o, h, l, c, v


def detect_var(o, h, l, c, v, bound="wick", P=RL.DEFAULT):
    sw, a, vr = RL.find_anchors(h, l, c, v, P)
    n = len(c)
    anchors = sorted([s for s in sw if s["t_anchor"] is not None], key=lambda s: s["t_anchor"])
    defenses = [s for s in sw if s["t_defense"] is not None]
    ranges = []
    for A in anchors:
        opp = "high" if A["kind"] == "low" else "low"
        cand = [s for s in defenses if s["kind"] == opp and s["p"] > A["p"] and s["p"] <= A["p"] + P["pair_window"]]
        if not cand:
            continue
        B = min(cand, key=lambda s: (s["t_defense"], s["p"]))
        if A["kind"] == "low":
            if l[A["p"] + 1:B["p"] + 1].min() < A["price"]:
                continue
            p_bot, p_top = A["p"], B["p"]
        else:
            if h[A["p"] + 1:B["p"] + 1].max() > A["price"]:
                continue
            p_bot, p_top = B["p"], A["p"]
        if bound == "wick":
            bot, top = l[p_bot], h[p_top]
        else:
            bot, top = min(o[p_bot], c[p_bot]), max(o[p_top], c[p_top])
        bot, top = float(bot), float(top)
        if not top > bot > 0:
            continue
        width = (top - bot) / bot
        t0 = max(A["t_anchor"], B["t_defense"])
        if t0 >= n or width < P["min_width"] or width > P["max_width"]:
            continue
        if not (bot < c[t0] < top):
            continue
        R = dict(version=RL.VERSION + "|" + bound, first=A["kind"], bot=bot, top=top, width=width, t_form=t0,
                 p_bot=p_bot, p_top=p_top,
                 vr_bot=(A["vr"] if A["kind"] == "low" else B["vr"]), vr_top=(A["vr"] if A["kind"] == "high" else B["vr"]),
                 status="suspected", t_confirm=None, events=[], t_end=None, end_reason=None)
        dup = any(Q["t_form"] <= t0 and (Q["t_end"] is None or Q["t_end"] > t0)
                  and abs(Q["bot"] / bot - 1) < 0.01 and abs(Q["top"] / top - 1) < 0.01 for Q in ranges)
        if dup:
            continue
        RL._life(R, h, l, c, a, P)
        ranges.append(R)
    return ranges, a


def entries(R, m):
    """Входы на возврате главного диапазона: список (t, side, ext, bot, top)."""
    main = np.full(m, -1, np.int64)
    for i in sorted(range(len(R)), key=lambda i: (R[i]["t_form"], -R[i]["width"])):
        r = R[i]
        e = r["t_end"] if r["t_end"] is not None else m
        main[r["t_form"]:e] = i
    out = []
    for i, r in enumerate(R):
        for e in r["events"]:
            if e["kind"] in ("spring", "upthrust") and e["t"] < m and main[e["t"]] == i:
                out.append((int(e["t"]), 1 if e["kind"] == "spring" else -1, float(e["ext"]), r["bot"], r["top"]))
    out.sort()
    return out


def coin(sym, check=False):
    """Входы обоих вариантов по монете; check=True — сверка wick с range_lexx.detect (те же диапазоны)."""
    g = hourly(sym)
    ts = g.index.to_numpy(np.int64)
    o, h, l, c, v = (g[x].to_numpy(float) for x in "ohlcv")
    first = int(np.argmax(np.isfinite(c))) if np.isfinite(c).any() else len(c)
    if len(c) - first < 100:
        return None
    ts = ts[first:]
    o, h, l, c, v = clean(o[first:], h[first:], l[first:], c[first:], v[first:])
    out = {"ts": ts, "atr": None}
    for b in ("wick", "body"):
        R, a = detect_var(o, h, l, c, v, b)
        out[b] = entries(R, len(c))
        out["n_ranges_" + b] = len(R)
        out["atr"] = a
        if check and b == "wick":
            R0 = RL.detect(h, l, c, v)
            out["same_as_source"] = bool(len(R0) == len(R) and all(
                (x["bot"], x["top"], x["t_form"], x["t_end"], len(x["events"])) ==
                (y["bot"], y["top"], y["t_form"], y["t_end"], len(y["events"])) for x, y in zip(R0, R)))
    out["c"] = c
    return out


def labels_hourly(sym):
    """Метки чтения Б на каждый час (как в часовой панели): f_rng_status, f_rng_pos (panel/rng.range_features),
    f_struct_4h (структура 4h, пивоты ±2, последний закрытый 4h-бар к закрытию часа). Для плацебо m7: часовая выкладка
    hourly_slim держит только вселенную (около 17 монет в месяц), поэтому метки считаются тем же кодом панели."""
    from panel import rng as PR, nb as NB, features as FT
    g = hourly(sym)
    ts = g.index.to_numpy(np.int64)
    o, h, l, c, v = (g[x].to_numpy(float) for x in "ohlcv")
    rf = PR.range_features(h, l, c, v)
    gg = g.reset_index().assign(qv=0.0)
    h4 = FT.resample(gg, 4 * H)
    i4 = h4.index.to_numpy(np.int64)
    s4 = NB.structure(h4.h.to_numpy(float), h4.l.to_numpy(float), 2)
    return pd.DataFrame(dict(ts=ts, f_rng_status=rf["f_rng_status"], f_rng_pos=rf["f_rng_pos"],
                             f_struct_4h=FT.map_closed(ts, 4 * H, i4, s4)))
