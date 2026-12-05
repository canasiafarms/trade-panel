"""Описательная печать «сделка дня» на классе А″ (SEL2) — 01-day-trade-print-spec-v1.1.md (Fable 04.12, проверка Opus
10-opus-crosscheck.md; v1.1 добавила §7 «таблица цели 5% / 10% в месяц»). Вносится до исходов строкой «поправки до исходов» в журнал 07.12, считается одним прогоном с SEL1+SEL2.
Не гипотеза: вердикта нет, в Holm не входит, t не печатается, вердикт SEL2 не меняет. Правило, риск и лимиты после чтения
исходов не меняются.

Решения реализации (до исходов, записаны в журнал вместе со строкой поправки):
- Пул: сигналы А″ с исполненным входом (R_net не пуст ⇔ entry_time не пуст, проверено по всей базе). Единица — монета ×
  сторона × день сигнала; R = среднее R_net её исполненных сигналов; открытие = min entry_time, закрытие = max exit_time.
- exit_time движка — закрытие бара выхода (проверено до исходов: у лимиток выход в баре исполнения даёт exit_time == entry_time,
  у маркет-входов минимум +15 мин). Выход реализуется строго раньше входа: сделка с закрытием < t видна входу в t,
  с закрытием == t — ещё открыта (правило 6 Fable §5).
- Строка W: сигналы с t_decision в 02:00–13:59 UTC (09:00–20:59 BKK); единица собирается только из них (621 / 394 / 260).
- День проекта — сутки UTC по времени открытия единицы. Порядок: открытие, затем больший qv монеты за день d−1 (d — день
  сигнала единицы, panel/daily.parquet), затем меньший uid единицы (min uid её сигналов) по алфавиту.
- Пропуск по лимиту не занимает день: следующая единица того же дня может быть взята. Взятая единица снимает остальные заявки дня.
- Риск: 1% депо на начало месяца (UTC); после −10% месяца база 0.5% до конца месяца; лимит стороны:
  риск = min(база, 1.5% − Σ риска открытых взятых единиц той же стороны); < 0.5% — пропуск; < базы — вход неполным риском.
- Неделя (пн 00:00 UTC): закрытый результат недели ≤ −6% от депо на начало недели → новых нет до понедельника.
  Месяц: ≤ −10% → база вдвое; ≤ −15% → новых нет до конца месяца. Флаги ставятся по закрытым сделкам и до конца недели/месяца
  не снимаются. Лимит дня (3 убытка или −3% закрытым за сутки UTC) не применяется, считается для сверки.
- Каждая строка считается с лимитами и «без лимитов» (риск всегда 1% от депо на начало месяца, без лимита стороны) —
  §3 «вторая строка: то же без лимитов» читается так, чтобы покрыть оба прочтения.
- Срезы P1 / P2: сделки — по периоду дня сигнала единицы; месяцы — по месяцу закрытия, календарь с 2021-04 (первый
  сигнал А″ 05.04.2021) по 2023-12 и 2024-01 … 2026-11 (последний месяц может включать закрытия после 30.11 — они
  относятся к ноябрьским единицам и идут в последний месяц P2).
- Ошибка среднего R: Ньюи–Уэст, лаг 8, по дневным средним (день открытия), дни без сделок не входят.
- Плацебо u7: розыгрыш 0, ряд u7, по сигналам единицы (той же строки) с покрытием — среднее; сравнивается только средний R
  на тех же взятых единицах. Счёт депо по u7 (на месте настоящей единицы во времени) — справочно.
- §7 (v1.1): восемь строк — ступени А″ / Б (2 из 4) / А″ все монеты / Б все монеты × W / все часы; обязательные K5, K7 и
  mr_untradable пусто везде (в K6′ оно уже есть); «все монеты» = K6а и K6б без топ-40. Сигналы с 05.04.2021 по 30.11.2026.
  Правило «сделка дня» и счёт депо — как выше (с лимитами; без лимитов — справочно). 95% интервал = среднее ± 1.96 × ошибка
  (NW 8 по дням). Нужное = цель / (сделок дня в месяц по прогону, срез «вместе») / 1%. Слова: нижняя граница ≥ нужного и плюс
  в P1 и P2 — «хватает»; верхняя < нужного — «не хватает»; иначе «не различить». Частоты до исходов сверены своим кодом
  (совпали до единицы: 394 / 1 009, 3 210 / 6 096, 2 849 / 6 386, 18 642 / 34 156).
"""
import math, os
import numpy as np, pandas as pd, pyarrow.parquet as pq
from . import common as K

W_UTC = (2, 13)
RISK, SIDE_CAP, MIN_RISK = 0.01, 0.015, 0.005
WEEK_STOP, MON_HALF, MON_STOP = -0.06, -0.10, -0.15
FIRST_MONTH = "2021-04"
DAILY = "/mnt/project-files/data/panel/daily.parquet"
COND1 = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/sel1_conditions_pre.parquet"
NOTES = [
    "Описательная печать, не гипотеза: вердикта нет, в Holm не входит, t не печатается. Доказательство — только критерии SEL2.",
    "«Первая исполненная за день» — не «лучшая сделка дня». В SEL1 вес «первый по времени» был отклонён; это другая величина.",
    "Главная строка — W (сигналы 09:00–20:59 BKK, правило R42). «Все часы» — если бы заявки ставились и ночью.",
    "При 4–7 сделках в месяц ошибка месячного результата ≈ 4–7% депо (разброс 1.9–2.6R × √n × 1%). Печать ничего не доказывает.",
    "Ни одна строка печати не основание для тени, веса или размера. Если SEL2 «не прошло» — «сделка дня» проверяется только "
    "новой записью на закрытом периоде.",
    "С плацебо u7 сравнивается только средний R на сделку. У u7 одна цель и срок 7 дней, без сопровождения движка: "
    "месяцы и просадки u7 — справочно.",
    "Расчётная опора (00-day-goal-math.md §4): при нулевом преимуществе и цели 1:3 убыточны 41% месяцев при 7 сделках "
    "в месяц и 71% при 4; при цели 1:7 — 37% при 7.",
]


# ---------- данные ----------
def load_times(uids, set_path, synth):
    """entry_time всегда; exit_time — только в реальном прогоне (в синтетике длительность случайная: исход не читается)."""
    cols = ["uid", "entry_time"] + ([] if synth is not None else ["exit_time"])
    t = pq.read_table(f"{set_path}/setups", columns=cols, filters=[("uid", "in", list(uids))]).to_pandas()
    if synth is not None:
        rng = np.random.default_rng(int(synth) + 7)
        bars = rng.geometric(1 / 40, len(t)) - 1                     # 0 … ; медиана ≈ 27 баров (≈ 7 ч)
        t["exit_time"] = t.entry_time + bars * 900_000.0
    return t


def load_u7(uids, path, synth):
    t = pq.read_table(path, columns=["uid", "row", "draw", "R_net"],
                      filters=[("row", "==", "u7"), ("draw", "==", 0)]).to_pandas()
    t = t[t.uid.isin(uids)]
    if synth is not None:
        t["R_net"] = np.random.default_rng(int(synth) + 11).normal(-0.12, 1.7, len(t))
    return t.set_index("uid").R_net


def load_qv():
    d = pd.read_parquet(DAILY, columns=["sym", "day", "qv"])
    return d.set_index(["sym", "day"]).qv


GOAL_NOEXIT = {}


def build_units(g, qv):
    """g — сигналы строки (исполненные), с entry_time/exit_time. → единицы с open/close/qv/uid_min."""
    assert g.entry_time.notna().all() and g.exit_time.notna().all()
    assert (g.exit_time >= g.entry_time).all()
    u = g.groupby("unit").agg(R=("R_net", "mean"), d=("d", "first"), symbol=("symbol", "first"),
                              date=("date", "first"), per=("per", "first"), open=("entry_time", "min"),
                              close=("exit_time", "max"), uid_min=("uid", "min"), n_sig=("uid", "size")).reset_index()
    prev = (pd.to_datetime(u.date) - pd.Timedelta(days=1)).to_numpy().astype("datetime64[ms]").astype("int64")
    u["qv_prev"] = qv.reindex(list(zip(u.symbol, prev))).to_numpy()
    u["_qv"] = u.qv_prev.fillna(-1.0)
    u = u.sort_values(["open", "_qv", "uid_min"], ascending=[True, False, True], kind="stable").drop(columns="_qv")
    return u.reset_index(drop=True)


# ---------- счёт депо ----------
def _month_start(ms):
    t = pd.Timestamp(int(ms), unit="ms")
    return int(pd.Timestamp(t.year, t.month, 1).value // 10**6)


def _next_month(ms):
    t = pd.Timestamp(int(ms), unit="ms")
    return int((pd.Timestamp(t.year, t.month, 1) + pd.offsets.MonthBegin(1)).value // 10**6)


def _week_start(ms):
    t = pd.Timestamp(int(ms), unit="ms").normalize()
    return int((t - pd.Timedelta(days=t.weekday())).value // 10**6)


def simulate(U, one_per_day, limits):
    """U — единицы в порядке выбора. Возвращает (сделки, счётчики, точки капитала по закрытиям)."""
    import heapq
    eq = 1.0
    cur_m = cur_w = None
    m_eq = w_eq = 1.0
    m_half = m_stop = w_stop = False
    pend = []                                   # (close, seq, side, risk_frac, pnl_frac_of_m_eq_at_entry*m_eq)
    open_risk = {1: 0.0, -1: 0.0}
    taken_days = set()
    trades, cnt, curve = [], dict(removed_one_per_day=0, skip_side=0, skip_week=0, skip_month15=0,
                                  partial_side=0, half_month=0), []

    def roll(t):
        nonlocal cur_m, cur_w, m_eq, w_eq, m_half, m_stop, w_stop
        ms, ws = _month_start(t), _week_start(t)
        if cur_m != ms:
            cur_m, m_eq, m_half, m_stop = ms, eq, False, False
        if cur_w != ws:
            cur_w, w_eq, w_stop = ws, eq, False

    def flags():
        nonlocal m_half, m_stop, w_stop
        if eq / m_eq - 1 <= MON_HALF:
            m_half = True
        if eq / m_eq - 1 <= MON_STOP:
            m_stop = True
        if eq / w_eq - 1 <= WEEK_STOP:
            w_stop = True

    def realize(upto, strict=True):
        nonlocal eq
        while pend and (pend[0][0] < upto if strict else True):
            c, _, side, rf, pnl, ti = heapq.heappop(pend)
            roll(c)
            eq += pnl
            open_risk[side] -= rf
            trades[ti]["pnl_frac_m"] = pnl / m_eq if m_eq else float("nan")
            curve.append((c, eq, pnl))
            flags()

    for i, r in enumerate(U.itertuples(index=False)):
        t = int(r.open)
        realize(t)
        roll(t)
        day = t // K.DAY_MS
        if one_per_day and day in taken_days:
            cnt["removed_one_per_day"] += 1
            continue
        if limits:
            if w_stop:
                cnt["skip_week"] += 1
                continue
            if m_stop:
                cnt["skip_month15"] += 1
                continue
            base = RISK / 2 if m_half else RISK
            rf = min(base, SIDE_CAP - open_risk[int(r.d)])
            if rf < MIN_RISK - 1e-12:
                cnt["skip_side"] += 1
                continue
            if m_half:
                cnt["half_month"] += 1
            if rf < base - 1e-12:
                cnt["partial_side"] += 1
        else:
            rf = RISK
        taken_days.add(day)
        risk_cash = rf * m_eq
        pnl = risk_cash * float(r.R)
        open_risk[int(r.d)] += rf
        trades.append(dict(unit=r.unit, d=int(r.d), per=r.per, open=t, close=int(r.close), R=float(r.R),
                           risk_frac=rf, pnl_frac_m=float("nan")))
        heapq.heappush(pend, (int(r.close), i, int(r.d), rf, pnl, len(trades) - 1))
    realize(None, strict=False)
    T = pd.DataFrame(trades)
    C = pd.DataFrame(curve, columns=["t", "equity", "pnl"])
    return T, cnt, C


# ---------- печать ----------
def nw_se(x, lag=8):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    v = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(math.sqrt(v / n)) if v > 0 else float("nan")


def _months(per):
    if per == "P1":
        return pd.period_range(FIRST_MONTH, K.P1[1][:7], freq="M")
    if per == "P2":
        return pd.period_range(K.P2[0][:7], K.P2[1][:7], freq="M")
    return pd.period_range(FIRST_MONTH, K.P2[1][:7], freq="M")


def _longest(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return int(best)


def summarize(T, C, cnt, per):
    months = _months(per)
    if per != "all":
        T = T[T.per == per] if len(T) else T
    lo = pd.Timestamp(months[0].start_time)
    hi = pd.Timestamp(months[-1].end_time)
    ndays = (min(hi, pd.Timestamp(K.P2[1]) + pd.Timedelta(days=1)) - max(lo, pd.Timestamp("2021-04-05"))).days
    out = dict(n_trades=int(len(T)), months=int(len(months)))
    if len(T) == 0:
        return out
    T = T.copy()
    T["oday"] = pd.to_datetime(T.open, unit="ms").dt.normalize()
    T["cmonth"] = pd.to_datetime(T.close, unit="ms").dt.to_period("M")
    T.loc[T.cmonth > months[-1], "cmonth"] = months[-1]          # закрытия после конца среза — в его последний месяц
    day = T.groupby("oday").R.mean().sort_index()
    out.update(per_month=round(len(T) / len(months), 2), share_days_with_trade=round(T.oday.nunique() / ndays, 4),
               mean_R=float(T.R.mean()), se_R_nw8_days=nw_se(day.to_numpy(), 8), n_days=int(len(day)),
               share_days_pos=round(float((T.groupby("oday").R.sum() > 0).mean()), 4),
               longest_loss_streak=_longest((T.sort_values("close").R < 0).to_numpy()),
               mean_risk_pct=round(float(T.risk_frac.mean() * 100), 3))
    mp = T.groupby("cmonth").pnl_frac_m.sum().reindex(months, fill_value=0.0) * 100
    mp = mp[mp.index.isin(months)]
    out.update(month_pct=dict(mean=float(mp.mean()), median=float(mp.median()), worst=float(mp.min()), best=float(mp.max()),
                              share_pos=round(float((mp > 0).mean()), 4), share_lt_m10=round(float((mp < -10).mean()), 4),
                              months_no_trade=int((T.groupby("cmonth").size().reindex(months, fill_value=0) == 0).sum()),
                              longest_neg_months=_longest((mp < 0).to_numpy())),
               by_month={str(k): round(float(v), 3) for k, v in mp.items()})
    # просадка по дням закрытия, капитал на начало среза = 1
    if len(C):
        c = C.copy()
        c["day"] = pd.to_datetime(c.t, unit="ms").dt.normalize()
        c = c[(c.day >= lo) & (c.day <= hi)] if per != "all" else c
        if len(c):
            e = c.groupby("day").equity.last()
            e0 = C[C.t < int(lo.value // 10**6)].equity.iloc[-1] if (per != "all" and (C.t < int(lo.value // 10**6)).any()) else 1.0
            path = np.concatenate([[e0], e.to_numpy()])
            peak = np.maximum.accumulate(path)
            out["max_dd_pct"] = float(((path / peak) - 1).min() * 100)
    return out


def day_limit_hits(C):
    """Сверка: сутки UTC с ≥ 3 убыточными закрытиями или закрытым результатом ≤ −3% (от капитала на начало суток)."""
    if not len(C):
        return 0
    c = C.copy()
    c["day"] = pd.to_datetime(c.t, unit="ms").dt.normalize()
    c["eq0"] = c.equity - c.pnl
    g = c.groupby("day").agg(n_loss=("pnl", lambda v: int((v < 0).sum())), pnl=("pnl", "sum"), eq0=("eq0", "first"))
    return int(((g.n_loss >= 3) | (g.pnl / g.eq0 <= -0.03)).sum())


def line(U, one_per_day, limits):
    T, cnt, C = simulate(U, one_per_day, limits)
    return dict(counts=cnt, day_limit_hits_check=day_limit_hits(C),
                **{p: summarize(T, C, cnt, p) for p in ("P1", "P2", "all")}), T


GOAL_FREQ_PRE = {("A2", "W"): 394, ("A2", "all_hours"): 1009, ("B", "W"): 3210, ("B", "all_hours"): 6096,
                 ("A2_all_coins", "W"): 2849, ("A2_all_coins", "all_hours"): 6386,
                 ("B_all_coins", "W"): 18642, ("B_all_coins", "all_hours"): 34156}
GOAL_FIRST_DAY = pd.Timestamp("2021-04-05")


def goal_word(lo, hi, need, p1, p2):
    if lo == lo and lo >= need and p1 > 0 and p2 > 0:
        return "хватает"
    if hi == hi and hi < need:
        return "не хватает"
    return "не различить"


def goal_table(sig, set_path, qv, synth):
    """§7 v1.1: таблица цели. Описательно, вердикта нет, в Holm не входит."""
    c1 = pd.read_parquet(COND1, columns=["uid", "K6a", "K6b"])
    x = sig.merge(c1, on="uid", how="left")
    ut = pq.read_table(f"{set_path}/setups", columns=["uid", "mr_untradable"],
                       filters=[("uid", "in", list(x.uid))]).to_pandas().set_index("uid").mr_untradable
    v = ut.reindex(x.uid)
    x["untr_empty"] = (v.isna() | v.astype(str).str.strip().isin(["", "None", "nan"])).to_numpy()
    kk = x[["K1", "K2", "K3", "K4"]].sum(axis=1)
    base = x.K5.astype(bool) & x.K7.astype(bool) & x.untr_empty
    k6p = x.K6p.astype(bool)
    k6w = (x.K6a == 1) & (x.K6b == 1)
    st = {"A2": base & k6p & (kk >= 3), "B": base & k6p & (kk >= 2),
          "A2_all_coins": base & k6w & (kk >= 3), "B_all_coins": base & k6w & (kk >= 2)}
    assert (st["A2"] == x.A2.astype(bool)).all(), "ступень А″ должна совпасть с классом SEL2"
    x = x[(x.date >= GOAL_FIRST_DAY) & (x.date <= pd.Timestamp(K.P2[1]))]
    st = {k: v.reindex(x.index) for k, v in st.items()}
    need_uids = set(x.uid[np.logical_or.reduce([v.to_numpy() for v in st.values()])])
    tm = load_times(need_uids, set_path, synth)
    x = x.merge(tm, on="uid", how="left").set_index(x.index)
    GOAL_NOEXIT.update(n=int((x.entry_time.notna() & x.exit_time.isna()).sum()))
    hr = pd.to_datetime(x.t_decision, unit="ms").dt.hour
    rows = []
    for nm, msk in st.items():
        for hn, hm in (("W", hr.between(*W_UTC)), ("all_hours", pd.Series(True, index=x.index))):
            g = x[msk & hm & x.entry_time.notna() & x.exit_time.notna()]      # без exit_time — вне печати (штаб 05.12, п. 1)
            U = build_units(g, qv)
            L, _ = line(U, True, True)
            Ln, _ = line(U, True, False)
            a = L["all"]
            m, se = a.get("mean_R", float("nan")), a.get("se_R_nw8_days", float("nan"))
            lo, hi = m - 1.96 * se, m + 1.96 * se
            pm = a.get("per_month", float("nan"))
            p1, p2 = L["P1"].get("mean_R", float("nan")), L["P2"].get("mean_R", float("nan"))
            r = dict(stage=nm, hours=hn, units_filled=int(len(U)), units_filled_pre=GOAL_FREQ_PRE[(nm, hn)],
                     day_trades_per_month=pm, mean_R=m, se_R=se, ci95=[lo, hi], P1_mean_R=p1, P2_mean_R=p2,
                     P1=L["P1"], P2=L["P2"], month_mean_pct=a.get("month_pct", {}).get("mean"),
                     max_dd_pct=a.get("max_dd_pct"), counts=L["counts"],
                     month_mean_pct_no_limits=Ln["all"].get("month_pct", {}).get("mean"),
                     max_dd_pct_no_limits=Ln["all"].get("max_dd_pct"))
            for goal in (5, 10):
                need = goal / pm / 1.0 if pm and pm == pm else float("nan")
                r[f"need_R_{goal}pct"] = need
                r[f"word_{goal}pct"] = goal_word(lo, hi, need, p1, p2)
            if synth is None:
                r["freq_check_pre"] = bool(abs(len(U) - r["units_filled_pre"]) <= 0.01 * r["units_filled_pre"])
            rows.append(r)
    return dict(note="§7 v1.1: описательно, вердикта нет, в Holm не входит, попытку не занимает. «Хватает» = только кандидат "
                     "на новую запись на закрытом периоде и тень; на бумагу и в вес не идёт. Восемь строк смотрятся разом: "
                     "одна «хватает» при семи «не хватает» — слабая наводка.", rows=rows)


def run(sig, set_path, pu7_path, synth=None, sel2_pass=None):
    if synth is None:
        import os, datetime as dt
        assert os.environ.get("SEL_RUN") == "journal" and dt.datetime.now(dt.timezone.utc) >= dt.datetime(2026, 12, 5, 5, 0, tzinfo=dt.timezone.utc), \
            "исходы только после строки журнала: прогон недели 50 с 05.12 12:00 BKK (PLAN.md Р2)"
    A2 = sig[sig.A2].copy()
    tm = load_times(A2.uid, set_path, synth)
    A2 = A2.merge(tm, on="uid", how="left")
    if synth is None:
        assert A2.entry_time.notna().all(), "в реальном прогоне R_net не пуст ⇔ вход исполнен"
    A2 = A2[A2.entry_time.notna()]          # в синтетике R_net есть у всех сигналов — оставить исполненные
    ne = A2.exit_time.isna()                # штаб 05.12, общее правило п. 1: вход без exit_time (обрыв P1 движка) — вне печати
    noexit = dict(n=int(ne.sum()), by_kind=A2[ne].kind.value_counts().to_dict() if "kind" in A2 else {},
                  dates=pd.to_datetime(A2[ne].t_decision, unit="ms").dt.strftime("%Y-%m-%d").value_counts().sort_index().to_dict())
    A2 = A2[~ne]
    qv = load_qv()
    u7 = load_u7(set(A2.uid), pu7_path, synth)
    hr = pd.to_datetime(A2.t_decision, unit="ms").dt.hour
    lines = {"W": A2[hr.between(*W_UTC)], "all_hours": A2}
    res = dict(notes=list(NOTES), spec="01-day-trade-print-spec-v1.1.md", noexit_excluded=noexit)
    if sel2_pass is False:
        res["title"] = "Так выглядел бы месяц без доказанного преимущества (SEL2 «не прошло»)"
    elif sel2_pass is True:
        res["title"] = "SEL2 «прошло»; печать описательная, основание для тени — только вердикт SEL2"
    for nm, g in lines.items():
        U = build_units(g, qv)
        L = dict(units_filled=int(len(U)), unit_days=int(U.date.nunique()),
                 qv_missing=int(U.qv_prev.isna().sum()))
        L["day_trade"], T = line(U, True, True)
        L["day_trade_no_limits"], _ = line(U, True, False)
        L["all_units"], _ = line(U, False, True)
        L["all_units_no_limits"], _ = line(U, False, False)
        # плацебо u7 на взятых единицах
        x = g[["unit", "uid"]].copy()
        x["P"] = u7.reindex(x.uid).to_numpy()
        cov = x.groupby("unit").P.agg(any_=lambda v: v.notna().any(), full=lambda v: v.notna().all(), P="mean")
        tk = T.set_index("unit") if len(T) else pd.DataFrame(columns=["R"])
        c = cov.reindex(tk.index)
        covered = c.any_.fillna(False).astype(bool)
        pl = dict(taken=int(len(tk)), covered_any=int(covered.sum()), covered_full=int(c.full.fillna(False).astype(bool).sum()),
                  coverage_flag=bool(len(tk) and covered.mean() < 0.95))
        if covered.any():
            sub = tk[covered]
            pl.update(mean_R_real=float(sub.R.mean()), mean_R_u7=float(c.P[covered].mean()),
                      diff_real_minus_u7=float((sub.R - c.P[covered]).mean()))
            Ur = U[U.unit.isin(sub.index)].copy()
            Up = Ur.copy()
            Up["R"] = c.P.reindex(Up.unit).to_numpy()
            pl["ref_real_deposit"], _ = line(Ur, True, True)
            pl["ref_u7_deposit"], _ = line(Up, True, True)
        L["placebo_u7"] = pl
        res[nm] = L
    res["goal_table_s7"] = goal_table(sig, set_path, qv, synth)
    res["goal_table_s7"]["noexit_excluded_in_goal_window"] = dict(GOAL_NOEXIT)
    return res
