"""Дневной блок лиги для вечернего отчёта Серёги (21:00 BKK, paper/evening.py читает готовый файл).

Только агрегаты и ЗАКРЫТЫЕ сделки. Открытые прогнозы (монета, сторона, уровни, тезис) сюда не попадают:
по SPEC league-v0.1 они не показываются Серёге, пока сделка открыта, чтобы не работать как сигнал.
Пишется кодом после каждого слота, модель не вызывается."""
import html, json, os, time
from collections import Counter
import numpy as np
import pandas as pd
from . import config as C
from . import journal

H = 3_600_000
EXIT = {1: "цель", -1: "стоп", -2: "стоп (цель в той же минуте)", 0: "по сроку"}
SIDE = {1: "лонг", -1: "шорт"}
WEEK_PCT = (0.7e6, 1.0e6)          # 1% недели ≈ 0.7–1 млн «вход Opus» (как в report.write_usage)
OWNERS_CODE = ("code_trend", "committee")


def _opus_eq(c):
    c = c.fillna(0)
    return float(((c.cache_write * 1.25 + c.cache_read * 0.1 + c.input_tokens + c.output_tokens * 5) * 0.6).sum())


def _short(s, n=160):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def build(con, now_ms=None, window_h=24):
    now_ms = now_ms or int(time.time() * 1000)
    t0 = now_ms - window_h * H
    slots = pd.read_sql("SELECT slot_ms, status, finished_ms FROM slots", con)
    fc = pd.read_sql("SELECT slot_ms, school, action, valid FROM forecasts", con)
    tr = pd.read_sql("SELECT t.*, f.thesis FROM trades t LEFT JOIN forecasts f "
                     "ON f.slot_ms=t.slot_ms AND f.school=t.owner AND f.sym=t.sym", con)
    calls = pd.read_sql("SELECT slot_ms, input_tokens, cache_write, cache_read, output_tokens FROM calls", con)

    # прогоны за окно: что было и что пропущено (ожидаемые часы — C.SLOT_HOURS)
    exp = [t for t in range((t0 // H + 1) * H, now_ms - 10 * 60_000, H) if (t // H) % 24 in C.SLOT_HOURS]
    st = dict(zip(slots.slot_ms, slots.status))
    runs = [{"slot_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(t / 1000)), "status": st.get(t, "пропущен")}
            for t in exp]

    # решения школ за окно: сколько сделок / вне рынка / брак (без монет и сторон)
    f = fc[(fc.slot_ms >= t0) & (fc.slot_ms <= now_ms)]
    schools = []
    for s in C.SCHOOLS:
        g = f[f.school == s]
        schools.append({"school": s, "decisions": int(len(g)),
                        "trades": int(((g.action.isin(["long", "short"])) & (g.valid == 1)).sum()),
                        "pass": int((g.action == "pass").sum()),
                        "invalid": int(((g.valid == 0)).sum())})
    w = tr[(tr.slot_ms >= t0) & (tr.slot_ms <= now_ms)]
    code_today = {o: int((w.owner == o).sum()) for o in OWNERS_CODE}

    # закрытые с прошлого раза (по моменту досчёта): здесь можно показать монету, сторону, тезис и итог
    done = tr[tr.status == "done"]
    closed = done[(done.resolved_ms >= t0) & (done.resolved_ms <= now_ms)].sort_values("exit_ms")
    closed_list = [{"owner": r.owner, "sym": r.sym.replace("USDT", ""), "side": SIDE.get(int(r.side), "?"),
                    "exit": EXIT.get(int(r.exit_code), "?"), "r_net": round(float(r.r_net), 2),
                    "hours": round((r.exit_ms - r.entry_ms) / H, 1),
                    "thesis": _short(r.thesis) if r.owner in C.SCHOOLS else ""}
                   for r in closed.itertuples()]
    nofill = int(((tr.status.isin(["nofill", "void"])) & (tr.resolved_ms >= t0)).sum())

    # накопленно с начала сезона: по владельцу; «случайная сторона» = среднее сделки и её зеркала
    cum = []
    for o in list(C.SCHOOLS) + list(OWNERS_CODE):
        d = done[done.owner == o]
        n_open = int(((tr.owner == o) & (tr.status == "open")).sum())
        if not len(d):
            cum.append({"owner": o, "closed": 0, "open": n_open})
            continue
        rnd = 0.5 * (d.r_net + d.r_mirror)
        cum.append({"owner": o, "closed": int(len(d)), "open": n_open,
                    "sum_r": round(float(d.r_net.sum()), 2), "mean_r": round(float(d.r_net.mean()), 3),
                    "win_pct": round(float((d.exit_code == 1).mean() * 100), 0),
                    "vs_random_r": round(float((d.r_net - rnd).mean()), 3)})

    c = calls[(calls.slot_ms >= t0) & (calls.slot_ms <= now_ms)]
    oe = _opus_eq(c) if len(c) else 0.0
    season_days = (now_ms - int(slots.slot_ms.min())) / (24 * H) if len(slots) else 0
    return {"generated_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(now_ms / 1000)), "window_h": window_h,
            "version": C.LEAGUE_VERSION, "season_day": int(season_days) + 1 if len(slots) else 0,
            "runs": runs, "schools": schools, "code_today": code_today,
            "closed": closed_list, "nofill_or_void": nofill, "cumulative": cum,
            "profiles": portfolios(con),
            "usage": {"calls": int(len(c)), "opus_eq_m": round(oe / 1e6, 2),
                      "week_pct": [round(oe / WEEK_PCT[1], 2), round(oe / WEEK_PCT[0], 2)]},
            "note": "Открытые прогнозы не показываются (SPEC). Накопленные цифры до 8 недель — шум, не вывод."}


NAMES = {"ict": "ICT", "range": "Диапазоны", "volume": "Объём", "trend": "Тренд", "crowd": "Против толпы",
         "lexx": "Lexx", "code_trend": "Правило кода", "committee": "Комитет"}


BIG_WIN_R, BIG_LOSS_R, MAX_SHOWN = 10.0, -2.0, 3   # правило Серёги 03.12: только выдающиеся (≥ +10% депо при 1% риска или ≤ −2R)


def standout(closed):
    x = [c for c in closed if c["owner"] in C.SCHOOLS and (c["r_net"] >= BIG_WIN_R or c["r_net"] <= BIG_LOSS_R)]
    return sorted(x, key=lambda c: -abs(c["r_net"]))[:MAX_SHOWN]


def text(d):
    """Короткий русский блок для Telegram (≈10–15 строк)."""
    L = [f"🏟 Лига агентов, день {d['season_day']} сезона"]
    ok = sum(r["status"] in ("ok", "partial") for r in d["runs"])
    miss = [r["slot_utc"] for r in d["runs"] if r["status"] not in ("ok", "partial")]
    L.append(f"Прогоны за сутки: {ok} из {len(d['runs'])}" + (f", пропущены: {', '.join(miss[:3])}"
                                                               f"{' и др.' if len(miss) > 3 else ''} UTC" if miss else ""))
    s = d["schools"]
    tot, trd = sum(x["decisions"] for x in s), sum(x["trades"] for x in s)
    if tot:
        L.append(f"Решений {tot}: сделок {trd}, вне рынка {tot - trd} ({(tot - trd) / tot:.0%})")
        L.append("По школам (сделок): " + ", ".join(f"{NAMES[x['school']]} {x['trades']}" for x in s)
                 + f"; комитет {d['code_today']['committee']}, правило кода {d['code_today']['code_trend']}")
    if d["closed"]:
        L.append(f"Закрылось сделок: {len(d['closed'])} (отдельно — только выдающиеся: ≥ +10R или ≤ −2R)")
        for x in standout(d["closed"]):
            L.append(f"• {NAMES[x['owner']]}: {x['sym']} {x['side']}, {x['exit']}, {x['r_net']:+.2f}R за {x['hours']:.0f} ч"
                     + (f" — {x['thesis']}" if x["thesis"] else ""))
    else:
        L.append("Закрытых сделок пока нет")
    cum = [x for x in d["cumulative"] if x.get("closed")]
    if cum:
        L.append("С начала сезона (закрыто, сумма R): " + ", ".join(
            f"{NAMES[x['owner']]} {x['closed']}/{x['sum_r']:+.1f}R" for x in cum))
    if d.get("profiles"):
        L.append(portfolios_line(d["profiles"]))
    u = d["usage"]
    L.append(f"Расход за сутки: {u['week_pct'][0]:.1f}–{u['week_pct'][1]:.1f}% недели ({u['calls']} вызовов)")
    L.append("До 8 недель цифры по школам — шум; открытые прогнозы не показываю.")
    return "\n".join(L)


STYLE = {"ict": "ICT: снятие ликвидности, FVG/OB, вход после свипа",
         "range": "фазы и диапазоны: вход на возврате в диапазон",
         "volume": "объём и VSA: усилие против результата",
         "trend": "тренд первым: структура D/4h, BOS, по BTC",
         "crowd": "против толпы: funding, OI, лонг/шорт",
         "lexx": "методики Lexx: АШ, Кларенс, Storyline",
         "code_trend": "правило кода без модели: BOS 4h по BTC, 3R",
         "committee": "≥3 школ в одну сторону, 0 против"}


def evening(d):
    """Формат ветки вечернего отчёта: lines (≤8, можно <b>, только агрегаты и закрытые сделки) + schools."""
    t = text(d).split("\n")
    head = f"<b>Лига агентов</b>, день {d['season_day']}: " + t[1][0].lower() + t[1][1:]
    body = [x for x in t[2:] if not x.startswith("До 8 недель")]
    closed_n = len(d["closed"])
    if closed_n:   # итог закрытых одной строкой вместо длинного списка, плюс до 2 примеров школ
        ex = Counter(c["exit"] for c in d["closed"])
        sr = sum(c["r_net"] for c in d["closed"] if c["owner"] in C.SCHOOLS)
        summ = f"Закрылось {closed_n}: " + ", ".join(f"{k} {v}" for k, v in ex.items()) + f"; школы в сумме {sr:+.1f}R"
        body = [x for x in body if not x.startswith("• ") and not x.startswith("Закрылось")]
        exs = [_short(x, 150) for x in t if x.startswith("• ")][:2]
        body = body[:2] + [summ] + exs + body[2:]
    body = [html.escape(x, quote=False) for x in body]          # тезисы агентов могут содержать < > &
    body = [x for x in body if not x.startswith("Профили")] + [x for x in body if x.startswith("Профили")]
    lines = ([head] + body)[:7] + ["<i>до 8 недель цифры по школам — шум; открытые прогнозы скрыты</i>"]
    cum = {x["owner"]: x for x in d["cumulative"]}
    schools = [{"id": o, "name": NAMES[o], "style": STYLE[o], "done": int(cum[o].get("closed", 0)),
                "open": int(cum[o].get("open", 0)), "sum_r": cum[o].get("sum_r"), "mean_r": cum[o].get("mean_r")}
               for o in list(C.SCHOOLS) + list(OWNERS_CODE)]
    return {"version": d["version"], "at": d["generated_utc"].replace(" ", "T") + ":00Z", "lines": lines,
            "schools": schools}


def _dump(obj, p):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    os.replace(tmp, p)


def write(db=C.DB, out_dir=None, now_ms=None, evening_file=True):
    out_dir = out_dir or os.path.join(C.ROOT, "daily")
    os.makedirs(out_dir, exist_ok=True)
    con = journal.connect(db)
    d = build(con, now_ms)
    d["text"] = text(d)
    p = os.path.join(out_dir, "league_daily.json")
    _dump(d, p)
    with open(os.path.join(out_dir, "league_daily.txt"), "w", encoding="utf-8") as f:
        f.write(d["text"] + "\n")
    if evening_file:
        _dump(evening(d), os.path.join(C.ROOT, "evening_summary.json"))   # читает paper/evening.py в 21:00 BKK
    return p


# Профили риска (просьба Серёги 03.12): три счёта кодом поверх тех же сделок школ, токенов не тратят.
# Правила записаны до того, как видны исходы сезона; главную метрику лиги не меняют (это иллюстрация).
PROFILES = {
    "safe":  {"name": "Сейф",  "risk": 0.005, "max_open": 3, "owners": C.SCHOOLS, "min_conv": 4, "min_pwin": 0.5},
    "norm":  {"name": "Норма", "risk": 0.010, "max_open": 6, "owners": C.SCHOOLS, "min_conv": 1, "min_pwin": 0.0},
    "risky": {"name": "Риск",  "risk": 0.020, "max_open": 99, "owners": tuple(C.SCHOOLS) + ("committee",),
              "min_conv": 1, "min_pwin": 0.0},
}


def portfolios(con):
    """Счёт без сложного процента: итог = Σ риск × R по закрытым; просадка от пика по моменту выхода.
    Лимит одновременно открытых — по времени входа (лишние сделки профиль не берёт)."""
    tr = pd.read_sql("SELECT owner, sym, side, status, entry_ms, exit_ms, r_net, conviction, p_win FROM trades "
                     "WHERE status IN ('done','open') AND entry_ms IS NOT NULL", con)
    out = {}
    for k, p in PROFILES.items():
        t = tr[tr.owner.isin(p["owners"])]
        t = t[(t.owner == "committee") | ((t.conviction.fillna(0) >= p["min_conv"]) & (t.p_win.fillna(0) >= p["min_pwin"]))]
        t = t.sort_values("entry_ms")
        taken, live = [], []
        for r in t.itertuples():
            live = [x for x in live if x.status == "open" or x.exit_ms > r.entry_ms]
            if len(live) >= p["max_open"] or any(x.sym == r.sym and x.side == r.side for x in live):
                continue                      # одна позиция на монету и сторону
            live.append(r)
            taken.append(r)
        d = pd.DataFrame([x._asdict() for x in taken]) if taken else pd.DataFrame(columns=t.columns)
        dn = d[d.status == "done"].sort_values("exit_ms") if len(d) else d
        eq = (dn.r_net * p["risk"] * 100).cumsum() if len(dn) else pd.Series(dtype=float)
        dd = float((eq - np.maximum.accumulate(np.r_[0.0, eq.values])[1:]).min()) if len(eq) else 0.0
        out[k] = {"name": p["name"], "risk_pct": p["risk"] * 100, "closed": int(len(dn)),
                  "open": int((d.status == "open").sum()) if len(d) else 0,
                  "pnl_pct": round(float(eq.iloc[-1]), 2) if len(eq) else 0.0, "max_dd_pct": round(min(dd, 0.0), 2)}
    return out


def portfolios_line(pf):
    return "Профили (итог / просадка, % депо): " + ", ".join(
        f"{v['name']} {v['risk_pct']:g}%: {v['pnl_pct']:+.1f} / {v['max_dd_pct']:.1f}" for v in pf.values())
