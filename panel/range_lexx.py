# Копия без изменений из paper/proposals/range_lexx/range_lexx.py (ветка «диапазоны», передано 03.12.2026), sha256 f3557b4a5ed8.
# Не править здесь: изменения — в источнике, затем скопировать заново и пересобрать панель.
"""range-lexx-v1: детектор торгового диапазона по Данику (Lexx).

Правило (reports/ranges-2026-12-02/criteria-danik.md):
- граница = касание С ОБЪЁМОМ (якорь): свинг-лой/хай, у которого объём бара (или соседа ±1) >= V x средний(20),
  и после него реакция >= R x ATR в течение react_bars баров. Безобъёмные экстремумы границами не бывают;
- по вектору: первая граница = первый якорь, вторая = первый противоположный свинг после него с защитой
  (объём >= V2 x средний, реакция >= R2 x ATR);
- выход за границу с возвратом за <= M баров = спринг/аптраст (границы не двигаются);
- закрытие за границей M баров подряд = выход из диапазона (диапазон закрыт);
- v1.1 (Серёга 03.12): диапазон ловится СРАЗУ по двум объёмным касаниям (верх и низ) — статус 'suspected' («подозрение»);
  'confirmed' = граница уже дала реакцию на возврате (информация, не требование). Каждое новое касание ОСЛАБЛЯЕТ границу
  (annotate: n_touch_*, strength_*). Вход по диапазону — только на ВОЗВРАТЕ внутрь после выхода/девиации (entry_signal),
  не на подходе к границе.
Все решения по закрытым барам; якорь признаётся только после k баров справа и реакции (без заглядывания вперёд).
"""
import numpy as np

VERSION = "range-lexx-v1.1"

DEFAULT = dict(
    k=3,             # свинг: экстремум среди k баров слева и справа
    vol_n=20,        # окно среднего объёма (предыдущие бары)
    V=1.8,           # объём якоря, x среднего (макс по бару и соседям +-1)
    V2=1.2,          # объём защиты второй границы
    R=3.0,           # реакция от якоря, x ATR14
    R2=2.0,          # реакция от второй границы, x ATR14
    react_bars=12,   # за сколько баров должна случиться реакция
    M=3,             # закрытий за границей подряд = выход (меньше = спринг/девиация)
    min_width=0.04,  # ширина диапазона, доля от низа
    max_width=0.40,
    max_age=24 * 30, # баров жизни диапазона (1h: 30 суток)
    touch_tol=0.005, # касание границы: в пределах 0.5 %
    pair_window=24 * 10,  # вторая граница должна появиться за это число баров после первой
)


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    out = np.full(len(c), np.nan)
    if len(c) > n:
        out[n] = tr[1:n + 1].mean()
        for i in range(n + 1, len(c)):
            out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def vol_ratio(v, n=20):
    cs = np.r_[0, np.cumsum(v)]
    m = np.full(len(v), np.nan)
    m[n:] = (cs[n:-1] - cs[:-n - 1]) / n   # среднее предыдущих n баров
    return v / m


def find_anchors(h, l, c, v, P=DEFAULT):
    """Якоря: список dict(kind='low'|'high', p=бар экстремума, t=бар признания, price, vr)."""
    k, n = P["k"], len(c)
    a = atr(h, l, c)
    vr = vol_ratio(v, P["vol_n"])
    out = []
    for p in range(k, n - k):
        lo_win = l[p - k:p + k + 1]
        hi_win = h[p - k:p + k + 1]
        for kind in ("low", "high"):
            if kind == "low" and l[p] != lo_win.min():
                continue
            if kind == "high" and h[p] != hi_win.max():
                continue
            w = vr[max(p - 1, 0):p + 2]
            vmax = np.nanmax(w) if np.isfinite(w).any() else np.nan
            if not np.isfinite(vmax) or not np.isfinite(a[p]):
                continue
            # реакция: first bar t in (p, p+react_bars] where move >= R*ATR
            seg_end = min(n, p + P["react_bars"] + 1)
            if kind == "low":
                mv = np.maximum.accumulate(h[p + 1:seg_end]) - l[p]
            else:
                mv = h[p] - np.minimum.accumulate(l[p + 1:seg_end])
            hit = np.where(mv >= P["R"] * a[p])[0]
            hit2 = np.where(mv >= P["R2"] * a[p])[0]
            t_conf = p + k
            out.append(dict(kind=kind, p=p, price=float(l[p] if kind == "low" else h[p]), vr=float(vmax),
                            atr=float(a[p]),
                            t_anchor=(max(t_conf, p + 1 + hit[0]) if (len(hit) and vmax >= P["V"]) else None),
                            t_defense=(max(t_conf, p + 1 + hit2[0]) if (len(hit2) and vmax >= P["V2"]) else None)))
    return out, a, vr


def detect(h, l, c, v, P=DEFAULT):
    """Возвращает список диапазонов с жизненным циклом (все времена — индексы баров, решения по закрытым барам)."""
    sw, a, vr = find_anchors(h, l, c, v, P)
    n = len(c)
    anchors = sorted([s for s in sw if s["t_anchor"] is not None], key=lambda s: s["t_anchor"])
    defenses = [s for s in sw if s["t_defense"] is not None]
    ranges = []
    busy_until = -1
    for A in anchors:
        opp = "high" if A["kind"] == "low" else "low"
        # первый противоположный свинг после якоря (по вектору) с защитой
        cand = [s for s in defenses if s["kind"] == opp and s["p"] > A["p"] and s["p"] <= A["p"] + P["pair_window"]]
        if not cand:
            continue
        # причинно: берём того, кто ПЕРВЫМ получил защиту (так решил бы живой цикл), при равенстве — более ранний свинг
        B = min(cand, key=lambda s: (s["t_defense"], s["p"]))
        # между A и B цена не должна уходить за A (иначе A уже не граница)
        if A["kind"] == "low":
            if l[A["p"] + 1:B["p"] + 1].min() < A["price"]:
                continue
            bot, top = A["price"], B["price"]
        else:
            if h[A["p"] + 1:B["p"] + 1].max() > A["price"]:
                continue
            bot, top = B["price"], A["price"]
        width = (top - bot) / bot
        t0 = max(A["t_anchor"], B["t_defense"])
        if t0 >= n or width < P["min_width"] or width > P["max_width"]:
            continue
        # с момента формирования цена должна быть внутри
        if not (bot < c[t0] < top):
            continue
        R = dict(version=VERSION, first=A["kind"], bot=bot, top=top, width=width, t_form=t0,
                 p_bot=(A["p"] if A["kind"] == "low" else B["p"]), p_top=(A["p"] if A["kind"] == "high" else B["p"]),
                 vr_bot=(A["vr"] if A["kind"] == "low" else B["vr"]), vr_top=(A["vr"] if A["kind"] == "high" else B["vr"]),
                 status="suspected", t_confirm=None, events=[], t_end=None, end_reason=None)
        dup = any(Q["t_form"] <= t0 and (Q["t_end"] is None or Q["t_end"] > t0)
                  and abs(Q["bot"] / bot - 1) < 0.01 and abs(Q["top"] / top - 1) < 0.01 for Q in ranges)
        if dup:
            continue
        _life(R, h, l, c, a, P)
        ranges.append(R)
    return ranges


def _life(R, h, l, c, a, P):
    n = len(c)
    bot, top, tol, M = R["bot"], R["top"], P["touch_tol"], P["M"]
    out_dn = out_up = 0
    exc = None  # активный выход за границу: (side, start, extreme)
    touch_armed = {"bot": False, "top": False}  # касание после ухода от границы
    pend = None
    for t in range(R["t_form"] + 1, n):
        if t - R["t_form"] > P["max_age"]:
            R["t_end"], R["end_reason"] = t, "age"
            return
        # выход вниз / вверх по закрытию
        out_dn = out_dn + 1 if c[t] < bot else 0
        out_up = out_up + 1 if c[t] > top else 0
        if out_dn >= M:
            R["t_end"], R["end_reason"] = t, "break_down"
            return
        if out_up >= M:
            R["t_end"], R["end_reason"] = t, "break_up"
            return
        # спринг / аптраст: прокол с возвратом
        if exc is None:
            if l[t] < bot:
                exc = ["spring", t, l[t]]
            elif h[t] > top:
                exc = ["upthrust", t, h[t]]
        else:
            if exc[0] == "spring":
                exc[2] = min(exc[2], l[t])
                if c[t] > bot:
                    R["events"].append(dict(kind="spring", t=t, t_start=exc[1], ext=float(exc[2])))
                    exc = None
            else:
                exc[2] = max(exc[2], h[t])
                if c[t] < top:
                    R["events"].append(dict(kind="upthrust", t=t, t_start=exc[1], ext=float(exc[2])))
                    exc = None
        # касание границы после ухода от неё на >= R x ATR; подтверждение = реакция внутрь >= R x ATR
        at = a[t] if np.isfinite(a[t]) else np.inf
        if not touch_armed["bot"] and h[t] - bot >= P["R"] * at:
            touch_armed["bot"] = True
        if not touch_armed["top"] and top - l[t] >= P["R"] * at:
            touch_armed["top"] = True
        for side in ("bot", "top"):
            lvl = bot if side == "bot" else top
            near = (l[t] <= lvl * (1 + tol)) if side == "bot" else (h[t] >= lvl * (1 - tol))
            if touch_armed[side] and near:
                R["events"].append(dict(kind=f"touch_{side}", t=t))
                touch_armed[side] = False
                if R["status"] == "suspected":
                    pend = (side, t, l[t] if side == "bot" else h[t], at)
        if R["status"] == "suspected" and pend is not None:
            side, tt, ext, at0 = pend
            if t - tt > P["react_bars"]:
                pend = None
            elif (side == "bot" and c[t] >= ext + P["R"] * at0 and c[t] < top) or \
                 (side == "top" and c[t] <= ext - P["R"] * at0 and c[t] > bot):
                R["status"], R["t_confirm"] = "confirmed", t
                pend = None
    R["t_end"], R["end_reason"] = None, "open"


def active_at(ranges, t):
    """Все диапазоны, действующие на закрытии бара t, в виде СНИМКА на t (статус и события только известные к t)."""
    out = []
    for R in ranges:
        if R["t_form"] <= t and (R["t_end"] is None or t < R["t_end"]):
            S = dict(R)
            S["status"] = "confirmed" if (R["t_confirm"] is not None and R["t_confirm"] <= t) else "suspected"
            if S["status"] == "suspected":
                S["t_confirm"] = None
            S["events"] = [e for e in R["events"] if e["t"] <= t]
            S["t_end"], S["end_reason"] = None, "open"
            out.append(S)
    return out


def main_range(ranges, t):
    """Один «главный» диапазон на баре t: самый свежий по t_form (текущая структура), при равенстве — более узкий."""
    act = active_at(ranges, t)
    if not act:
        return None
    return max(act, key=lambda S: (S["t_form"], -S["width"]))


def annotate(S, h, l, t, P=DEFAULT):
    """Признаки правил Серёги на баре t (только прошлое): число касаний границ и «ликвидность с другой стороны не снята».
    n_touch_bot/top: формирование = 1-е касание + touch_* события. После спринга без похода к верху -> spring_no_top=True
    (на истории следующее касание низа держит реже: 0.29 против 0.42, см. reports/ranges-2026-12-02/rules-check.md)."""
    tol = P["touch_tol"]
    ev = [e for e in S["events"] if e["t"] <= t]
    S["n_touch_bot"] = 1 + sum(e["kind"] == "touch_bot" for e in ev)
    S["n_touch_top"] = 1 + sum(e["kind"] == "touch_top" for e in ev)
    spr = [e["t"] for e in ev if e["kind"] == "spring"]
    ut = [e["t"] for e in ev if e["kind"] == "upthrust"]
    S["spring_no_top"] = bool(spr and h[spr[-1]:t + 1].max() < S["top"] * (1 - tol))
    S["upthrust_no_bot"] = bool(ut and l[ut[-1]:t + 1].min() > S["bot"] * (1 + tol))
    lab = {1: "нетронута", 2: "1 тест", 3: "2 теста"}
    S["strength_bot"] = lab.get(S["n_touch_bot"], "слабая (3+ тестов)")
    S["strength_top"] = lab.get(S["n_touch_top"], "слабая (3+ тестов)")
    return S


def entry_signal(S, t):
    """Сигнал входа по диапазону на баре t: только ВОЗВРАТ внутрь после выхода за границу/девиации.
    'long' — спринг закрылся обратно выше низа на баре t; 'short' — аптраст закрылся ниже верха. Иначе None.
    Подход к границе изнутри сигналом не является."""
    for e in S["events"]:
        if e["t"] == t and e["kind"] == "spring":
            return "long"
        if e["t"] == t and e["kind"] == "upthrust":
            return "short"
    return None
