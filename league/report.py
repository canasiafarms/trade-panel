"""Сводка лиги (SPEC §7). Наблюдение для ошибки — день UTC (среднее по сделкам дня): монеты и агенты ходят вместе.

Мерила на сделку (R после издержек):
  vs rnd_dir   = R − (R + R_зеркала)/2       — выбор стороны против случайной стороны с той же геометрией
  vs long_all  = R − R_лонга                 — против «всегда лонг» той же геометрией
  vs trend_all = R − R_по_тренду_D           — против «всегда по тренду D монеты»
  vs field     = R − среднее по всем монетам слота обеим сторонам — выбор монеты и стороны вместе
M2: IC — ранговая корреляция bias_24h с ходом монеты относительно BTC за 24 ч, по слотам.
Главная метрика (Fable, запись до прогона): все школы вместе vs rnd_dir. По школам — поправка Холма на 6 сравнений.
"""
import datetime as dt, json, math, os
import numpy as np
import pandas as pd
from . import config as C, journal

H = 3_600_000


def tstat(x):
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    if len(x) < 3 or x.std(ddof=1) == 0:
        return np.nan, len(x)
    return x.mean() / (x.std(ddof=1) / math.sqrt(len(x))), len(x)


def nw_t(x, lag=1):
    """t среднего с поправкой Ньюи–Уэста (Бартлетт, лаг 1): прогнозы соседних дней перекрываются."""
    x = np.asarray([v for v in x if v is not None and not np.isnan(v)], float)
    n = len(x)
    if n < 5:
        return np.nan, n
    e = x - x.mean()
    v = (e @ e) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return (x.mean() / math.sqrt(v / n), n) if v > 0 else (np.nan, n)


def p_one_sided(t):
    return 0.5 * math.erfc(t / math.sqrt(2)) if not np.isnan(t) else np.nan


def holm(pvals):
    """{name: p} -> {name: прошёл} при alpha 0.05 (односторонне)."""
    items = sorted(((p, k) for k, p in pvals.items() if not np.isnan(p)))
    out, m, ok = {}, len(items), True
    for i, (p, k) in enumerate(items):
        ok = ok and p <= 0.05 / (m - i)
        out[k] = ok
    return out


def day_means(df, col):
    d = df.dropna(subset=[col])
    if not len(d):
        return pd.Series(dtype=float)
    return d.groupby(d.slot_ms // (24 * H))[col].mean()


def load(con):
    tr = pd.read_sql("SELECT t.*, f.trend_side AS tside FROM trades t LEFT JOIN feats f ON f.slot_ms=t.slot_ms AND f.sym=t.sym", con)
    fc = pd.read_sql("SELECT * FROM forecasts", con)
    mv = pd.read_sql("SELECT * FROM moves", con)
    calls = pd.read_sql("SELECT * FROM calls", con)
    slots = pd.read_sql("SELECT * FROM slots", con)
    return tr, fc, mv, calls, slots


def enrich(tr):
    d = tr[tr.status == "done"].copy()
    d["r_long"] = np.where(d.side == 1, d.r_net, d.r_mirror)
    d["r_trend"] = np.where(d.tside == d.side, d.r_net, np.where(d.tside == -d.side, d.r_mirror, np.nan))
    d["d_rnd"] = d.r_net - 0.5 * (d.r_net + d.r_mirror)
    d["d_long"] = d.r_net - d.r_long
    d["d_trend"] = d.r_net - d.r_trend
    d["d_field"] = d.r_net - d.r_field
    d["win"] = (d.exit_code == 1).astype(float)
    return d


def owner_stats(d, all_tr, owner):
    x = d[d.owner == owner]
    a = all_tr[all_tr.owner == owner]
    st = {"owner": owner, "trades": int(len(a)), "done": int(len(x)), "open": int((a.status == "open").sum()),
          "nofill": int((a.status == "nofill").sum()), "void": int((a.status == "void").sum())}
    if not len(x):
        return st
    eq = x.sort_values("exit_ms").r_net.cumsum()
    st.update({"mean_r": x.r_net.mean(), "sum_r": x.r_net.sum(), "win": x.win.mean(),
               "max_dd_r": float((eq.cummax() - eq).max()), "cost_r": x.cost_r.mean(),
               "stop_pct": x.stop_pct.median() * 100, "rr": (x.target_pct / x.stop_pct).median(),
               "hold_h": ((x.exit_ms - x.entry_ms) / H).median()})
    for k in ("d_rnd", "d_long", "d_trend", "d_field", "r_net"):
        dm = day_means(x, k)
        t, n = tstat(dm.values)
        st[f"{k}_mean"] = x[k].mean()
        st[f"{k}_t"] = t
        st["days"] = n
    if x.p_win.notna().any():
        y = x.dropna(subset=["p_win"])
        st["brier"] = float(((y.p_win - y.win) ** 2).mean())
        st["p_avg"] = float(y.p_win.mean())
    return st


def ic_stats(fc, mv):
    m = fc.merge(mv, on=["slot_ms", "sym"])
    m = m[(m.sym != "BTCUSDT") & m.bias_24h.notna()]
    out = {}
    for sch, g in m.groupby("school"):
        ics = []
        for s, gg in g.groupby("slot_ms"):
            if gg.bias_24h.nunique() > 1 and len(gg) >= 5:
                ics.append(gg.bias_24h.rank().corr(gg.ret24h_vs_btc_pct.rank()))
        dm = pd.Series(ics, index=[s for s, gg in g.groupby("slot_ms") if gg.bias_24h.nunique() > 1 and len(gg) >= 5])
        dm = dm.groupby(dm.index // (24 * H)).mean() if len(dm) else dm
        t, n = tstat(dm.values)
        out[sch] = {"ic": float(np.mean(ics)) if ics else np.nan, "ic_t": t, "slots": len(ics)}
    return out


def ic_pooled(fc, mv):
    """M2 вместе: IC каждой школы в слоте, среднее по школам -> по дням -> t Ньюи–Уэста."""
    m = fc.merge(mv, on=["slot_ms", "sym"])
    m = m[(m.sym != "BTCUSDT") & m.bias_24h.notna() & m.school.isin(C.SCHOOLS)]
    rows = []
    for (slot, sch), g in m.groupby(["slot_ms", "school"]):
        if g.bias_24h.nunique() > 1 and len(g) >= 5:
            rows.append((slot, g.bias_24h.rank().corr(g.ret24h_vs_btc_pct.rank())))
    if not rows:
        return np.nan, np.nan, 0
    df = pd.DataFrame(rows, columns=["slot", "ic"])
    day = df.groupby(df.slot // (24 * H)).ic.mean()
    t, n = nw_t(day.values)
    return float(df.ic.mean()), t, n


def slot_coverage(slots):
    """Ожидаемые слоты от первого до последнего прошедшего против записанных: пропуски, в т.ч. когда ПК был выключен."""
    if not len(slots):
        return 0, 0, []
    t0 = int(slots.slot_ms.min())
    now = int(pd.Timestamp.now(tz="UTC").value // 1_000_000)
    exp = [t for t in range(t0 // H * H, now - H, H) if (t // H) % 24 in C.SLOT_HOURS and t >= t0]
    have = set(slots[slots.status.isin(["ok", "partial"])].slot_ms)
    miss = [t for t in exp if t not in have]
    return len(exp), len(exp) - len(miss), miss


def direction_acc(d, mv):
    m = d.merge(mv[["slot_ms", "sym", "ret4h_pct", "ret24h_pct"]], on=["slot_ms", "sym"], how="left", suffixes=("", "_m"))
    out = {}
    for o, g in m.groupby("owner"):
        out[o] = {"acc4h": float((np.sign(g.ret4h_pct_m) == g.side).mean()) if g.ret4h_pct_m.notna().any() else np.nan,
                  "acc24h": float((np.sign(g.ret24h_pct_m) == g.side).mean()) if g.ret24h_pct_m.notna().any() else np.nan}
    return out


def tokens_per_day(calls):
    if not len(calls):
        return pd.DataFrame()
    c = calls.copy()
    c["day"] = pd.to_datetime(c.slot_ms, unit="ms").dt.strftime("%Y-%m-%d")
    for k in ("input_tokens", "cache_write", "cache_read", "output_tokens"):
        c[k] = c[k].fillna(0)
    return c.groupby("day").agg(calls=("school", "count"), ok=("ok", "sum"), cache_write=("cache_write", "sum"),
                                cache_read=("cache_read", "sum"), output=("output_tokens", "sum"),
                                api_usd=("cost_usd", "sum"))


def pc(x):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.0f}"


def f2(x, n=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{n}f}"


def build(db=C.DB):
    con = journal.connect(db)
    tr, fc, mv, calls, slots = load(con)
    d = enrich(tr)
    owners = list(C.SCHOOLS) + ["committee", "code_trend"]
    stats = {o: owner_stats(d, tr, o) for o in owners}
    agents_only = d[d.owner.isin(C.SCHOOLS)]
    pooled_t, pooled_n = nw_t(day_means(agents_only, "d_rnd").values)
    m2_ic, m2_t, m2_n = ic_pooled(fc, mv)
    n_exp, n_got, missed = slot_coverage(slots)
    ic = ic_stats(fc, mv)
    acc = direction_acc(d, mv)
    holm_ok = holm({o: p_one_sided(stats[o].get("d_rnd_t", np.nan)) for o in C.SCHOOLS})
    tok = tokens_per_day(calls)
    n_slots = len(slots)
    ok_slots = int(slots.status.isin(["ok", "partial"]).sum()) if len(slots) else 0
    fcv = fc[fc.school.isin(C.SCHOOLS)]
    L = [f"# Лига агентов — сводка {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC ({C.LEAGUE_VERSION})", "",
         "Прогнозы лиги — эксперимент, не сигналы. Сделок по ним не открываем.", "",
         f"Слоты: ожидалось {n_exp}, прошло {n_got}, пропущено {n_exp - n_got}"
         + (f" ({', '.join(pd.Timestamp(t, unit='ms').strftime('%m-%d %H') for t in missed[:12])}"
            + (" …" if len(missed) > 12 else "") + " UTC)" if missed else "") + ". "
         f"Сделок агентов всего {int(tr.owner.isin(C.SCHOOLS).sum())}, досчитано {len(agents_only)}.", "",
         "**Две главные метрики (запись до прогона, порог t > 2.25 каждая; на 12-й неделе t > 2.5; t с поправкой Ньюи–Уэста по дням):**",
         f"- M1, все школы вместе против случайной стороны: {f2(agents_only.d_rnd.mean() if len(agents_only) else np.nan, 3)}R "
         f"на сделку, t {f2(pooled_t)} по {pooled_n} дням.",
         f"- M2, все школы вместе, связь bias_24h с ходом монеты относительно BTC за 24 ч: IC {f2(m2_ic, 3)}, t {f2(m2_t)} по {m2_n} дням.",
         "Вес в «динозавре» — только при M1.", "",
         "| Участник | Сделок (досч.) | Пропуск % | Ср. R | Сумма R | Win | vs случ. (t) | vs лонг (t) | vs тренд (t) | vs поле (t) | IC (t) | Точн. 4ч/24ч | Brier | Худш. просадка R |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in owners:
        s = stats[o]
        pr = fcv[fcv.school == o]
        pas = f"{(pr.action == 'pass').mean() * 100:.0f}" if len(pr) else "—"
        icx = ic.get(o, {})
        ac = acc.get(o, {})
        mark = " ✓" if holm_ok.get(o) else ""
        brier = s.get("brier")
        dd = s.get("max_dd_r")
        L.append(f"| {o}{mark} | {s['trades']} ({s['done']}) | {pas} | {f2(s.get('mean_r'))} | {f2(s.get('sum_r'), 1)} | "
                 f"{pc(s.get('win'))}% | "
                 f"{f2(s.get('d_rnd_mean'))} ({f2(s.get('d_rnd_t'), 1)}) | {f2(s.get('d_long_mean'))} ({f2(s.get('d_long_t'), 1)}) | "
                 f"{f2(s.get('d_trend_mean'))} ({f2(s.get('d_trend_t'), 1)}) | {f2(s.get('d_field_mean'))} ({f2(s.get('d_field_t'), 1)}) | "
                 f"{f2(icx.get('ic'))} ({f2(icx.get('ic_t'), 1)}) | {pc(ac.get('acc4h'))}/{pc(ac.get('acc24h'))}% | "
                 f"{'—' if brier is None or np.isnan(brier) else f'{brier:.3f}'} | {'—' if dd is None or np.isnan(dd) else f'{dd:.1f}'} |")
    L += ["", "✓ — прошёл порог с поправкой Холма на 6 школ (только на итоговой неделе имеет смысл; промежуточные взгляды — описание).",
          "", "## Расход модели по дням", ""]
    if len(tok):
        L += ["| День | Вызовов | Успешно | Запись в кэш, тыс. ток. | Чтение кэша, тыс. | Выход, тыс. | По прайсу API, $ |",
              "|---|---|---|---|---|---|---|"]
        for day, r in tok.iterrows():
            L.append(f"| {day} | {int(r.calls)} | {int(r.ok)} | {r.cache_write / 1e3:.0f} | {r.cache_read / 1e3:.0f} | "
                     f"{r.output / 1e3:.0f} | {r.api_usd:.2f} |")
    inval = fcv[(fcv.valid == 0)]
    if len(inval):
        L += ["", "## Недействительные прогнозы", ""] + [f"- {k}: {v}" for k, v in
                                                        inval.groupby(["school", "reason"]).size().items()]
    return "\n".join(L), stats


def telegram_text(stats, db=C.DB):
    """Короткая недельная строка для Telegram (без сигналов)."""
    lines = ["Лига агентов, неделя: итоги в R после издержек (не сигналы)"]
    for o in list(C.SCHOOLS) + ["committee", "code_trend"]:
        s = stats[o]
        if s.get("done"):
            lines.append(f"{o}: {s['done']} сд., ср. {s['mean_r']:+.2f}R, vs случ. {s['d_rnd_mean']:+.2f}R")
    return "\n".join(lines)


def main(db=C.DB, log=print):
    text, stats = build(db)
    out = os.path.join(C.ROOT, "reports")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"league_{dt.datetime.now(dt.timezone.utc):%Y%m%d}.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    log(f"сводка: {p}")
    return p, telegram_text(stats, db)


def write_usage(db=C.DB, path=C.USAGE_FILE, log=print):
    """Расход лиги по суткам (код, по счётчикам вызовов). Вес для доли недели — как в ревью Fable 03.12:
    (запись кэша × 1.25 + чтение × 0.1 + вход × 1 + выход × 5) × 0.6 (Sonnet к Opus) = «вход Opus»;
    1% недели ≈ 0.7–1 млн таких токенов (оценка schedule.md). Сырые токены — рядом."""
    con = journal.connect(db)
    c = pd.read_sql("SELECT slot_ms, ok, input_tokens, cache_write, cache_read, output_tokens, cost_usd FROM calls", con)
    if not len(c):
        return None
    c = c.fillna(0)
    c["day"] = pd.to_datetime(c.slot_ms, unit="ms", utc=True).dt.strftime("%Y-%m-%d")   # сутки с 07:00 BKK = UTC-дата
    g = c.groupby("day").agg(calls=("ok", "count"), ok=("ok", "sum"), inp=("input_tokens", "sum"),
                             cw=("cache_write", "sum"), cr=("cache_read", "sum"), out=("output_tokens", "sum"),
                             usd=("cost_usd", "sum"))
    g["raw"] = g.inp + g.cw + g.cr + g.out
    g["opus_eq"] = (g.cw * 1.25 + g.cr * 0.1 + g.inp + g.out * 5) * 0.6
    L = ["# Расход лиги агентов по суткам (с 07:00 по Бангкоку = дата UTC)", "",
         "Считает код по счётчикам вызовов `claude -p`. Доля недели — оценка: 1% недели ≈ 0.7–1 млн «входных токенов Opus».",
         "Потолок лиги — 5% недели (ревью Fable 03.12). Выше 5% — один слот в сутки, ниже 3% — три.", "",
         "| Сутки (с 07:00 BKK) | Вызовов | Успешно | Сырые токены, млн | Вес «Opus», млн | % недели за сутки | По прайсу API, $ |",
         "|---|---|---|---|---|---|---|"]
    for day, r in g.iterrows():
        L.append(f"| {day} | {int(r.calls)} | {int(r.ok)} | {r.raw / 1e6:.2f} | {r.opus_eq / 1e6:.2f} | "
                 f"{r.opus_eq / 1e6:.2f}–{r.opus_eq / 0.7e6:.2f}% | {r.usd:.2f} |")
    L.append("")
    L.append("За неделю при таком темпе (последние сутки × 7): "
             f"{g.opus_eq.iloc[-1] * 7 / 1e6:.1f}–{g.opus_eq.iloc[-1] * 7 / 0.7e6:.1f}% недели.")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"расход: {path}")
    return path
