"""REG2 — фон рынка: голоса B1–B4 по одному (запись 04-prereg-REG2-v1.0.md, ревью 05-fable-review-REG2.md, шаги до
исходов 06-REG2-pre-outcome-checks.md с правкой дублей B4 и условиями Fable (а)–(г)).

    REG2_SYNTH=<seed> python3 -m own.reg2 run      # проверка кода: исходы НЕ читаются, вместо них синтетика
    REG2_RUN=journal  python3 -m own.reg2 run      # реальные исходы, не раньше 05.12 12:00 BKK (PLAN.md Р2)

Решения реализации, записаны до исходов (журнал недели 50), не меняются после:
- Голоса на день D (то, что известно к 00:00 UTC дня D): B1 — среднее страха и жадности D−7…D−1; B2 — изменение
  стейблкоинов за 30 дней на конец D−1, перцентиль за 365 дней (вторичное: запаздывание 3 дня); B3 — шок по закрытию
  дневного бара (−8% за день или −15% за 3 дня), голос −1 на 7 дней после дня-шока; B4 — главный подтверждённый
  диапазон BTC на 4h с правкой дублей (а)–(б), трети, голос на последнем закрытом 4h-баре (на 00:00 UTC — для базы B,
  на момент сигнала — для базы S). Код признаков — own/reg2_pre.py без изменений.
- База B: строки топ-40 (u_main), исход dy_tb_{L|S}_s10_t30_h5d, «за» = сторона голоса, «против» = обратная, дни с
  голосом ≠ 0. Величина — среднее по дням (поправка v1.1 к §0.5: «для будущих записей с единицей „день“ и стойким
  условием — та же статистика»). Зачётное t — в строгую сторону меньшее по модулю из трёх: t по неделям (как записано
  в REG2: меньшая из простой и NW 2), t_main по дням (NW, лаг 10) и t по недельным суммам отклонений (NW 2); все три > 0.
- База S: сигналы сетапов kind real / rejected / shadow_rr с исполненным входом (R_net), единица монета × сторона ×
  день; на день — среднее единиц «за» минус среднее «против» (дни, где есть обе стороны); t — меньшее по модулю из
  t_main (дни, NW 8) и t по недельным суммам отклонений (NW 2), оба > 0. Для B4 база S главная и только альты (без BTC),
  голос на момент сигнала (последний 4h-бар с закрытием ≤ t_decision).
- Главная база: B1–B3 — B, B4 — S. Критерии H-BG-k: разница ≥ +0.05R, зачётное t > 3, знак одинаков в P1 и P2, без
  топ-3 монет (по сумме R «за») знак тот же, разница больше, чем у плацебо движка (kind = placebo, R_net, сторона
  записи, голос на день или момент записи, то же построение, что база S). Holm по четырём; p печатаются для семьи спринта.
- Плацебо u7 панели — описательно (голос на момент случайного входа u7, сторона связанного сигнала).
- Отрицательный контроль: голоса, сдвинутые на 90 и 180 дней назад, не должны проходить (разница ≥ 0.05 и t > 3).
- Вторичные (не в зачёт): B1 «против толпы» (обратный знак), B2 с запаздыванием 3 дня, B3 симметрично (рост ≥ +8% /
  +15% → +1), B4 на дневных и 1h-барах, B4 «у границы» 15%, B4 ширина ≤ 20%; B5 (ETF, только P2) — описание.
- H-BG-6 — только если прошёл хотя бы один B1–B4: REG′ = REG v1.0 + прошедшие голоса (только добавляются); порог
  направления — целое, при котором доля дней со стороной у REG′ ближе всего к REG v1.0 (только признаки); разница
  REG′ − REG по разрыву «за − против» базы B печатается с бутстрэпом блоками по 4 недели; смену не решает (только тень).
"""
import json, math, os, sys, datetime as dt
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy import stats
from . import common as K
from . import reg as REG
from . import reg2_pre as R2

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
SET = "/mnt/project-files/data/panel/setups/setups"
PU7 = "/mnt/project-files/data/panel/setups/placebo_u7/placebo_u7.parquet"
RUN_FROM = dt.datetime(2026, 12, 5, 5, 0, tzinfo=dt.timezone.utc)
P2_END = pd.Timestamp(K.P2[1])
MIN_DIFF, T_PASS = 0.05, 3.0
LAG_S = 8
FEATS = ["B1", "B2", "B3", "B4"]
MAIN_BASE = {"B1": "B", "B2": "B", "B3": "B", "B4": "S"}
DAYS = pd.date_range("2020-12-01", "2026-12-03", freq="D")


# ---------------------------------------------------------------- голоса (признаки, без исходов)
def b3_votes(sym=False):
    b = R2.btc_bars("1D")
    r1, r3 = b.c.pct_change(), b.c.pct_change(3)
    dn = ((r1 <= -0.08) | (r3 <= -0.15)).fillna(False)
    up = ((r1 >= 0.08) | (r3 >= 0.15)).fillna(False)
    v = pd.Series(0, index=b.index)
    ev = [(d, -1) for d in b.index[dn.to_numpy()]] + ([(d, 1) for d in b.index[up.to_numpy()]] if sym else [])
    for d, s in sorted(ev):                 # позднее событие перекрывает раннее
        # метка бара = его закрытие (00:00 D+1): шок дня D действует на решения D+1…D+7 — метки d … d+6 дней
        # (исправление реализации до исходов, по сверке со вторым кодом 05.12; было d+1 … d+7)
        v[(v.index >= d) & (v.index < d + pd.Timedelta(days=7))] = s
    return v.reindex(DAYS).fillna(0)


def b4_intraday(rule="4h", **kw):
    """Голос B4 по барам с меткой времени закрытия; возвращает ряд по закрытию бара."""
    b = R2.btc_bars(rule)
    _, S = R2.b4_series(b, dedupe=True, **kw)
    return S.vote.astype(int)


def b4_intraday_nodedupe(rule="1h"):
    """Печать: 1h без правила дублей (как печать до исходов 06 §, 6.0% / 4.6% дней); вопрос штабу 05.12."""
    b = R2.btc_bars(rule)
    _, S = R2.b4_series(b, dedupe=False)
    return S.vote.astype(int)


def b4_daily(s):
    """Голос на 00:00 UTC дня D = последний бар с закрытием ≤ D 00:00."""
    return s.reindex(DAYS, method="ffill").fillna(0).astype(int)


def b5_votes():
    bg = R2.BG
    e = pd.read_csv(f"{bg}/etf_btc.csv", parse_dates=["date"]).set_index("date").total_musd
    h = pd.read_csv(f"{bg}/etf_eth.csv", parse_dates=["date"]).set_index("date").total_musd
    f = e.add(h.reindex(e.index).fillna(0), fill_value=0).sort_index()
    s10 = f.rolling(10, min_periods=10).sum()
    pr = s10.rolling(250, min_periods=250).apply(          # 05.12 до исходов: голос только при полном окне 250 дней
        lambda x: (x <= x[-1]).mean(), raw=True)
    v = pd.Series(np.select([pr >= 0.8, pr <= 0.2], [1, -1], 0), index=pr.index)
    v.index = v.index + pd.Timedelta(days=2)          # торговый день T известен к D = T + 2 (запись: «обычно D−2»)
    return v[~v.index.duplicated(keep="last")].reindex(DAYS, method="ffill", limit=4).fillna(0).astype(int)


def all_votes():
    bb = R2.b1_b2_votes()
    s4 = b4_intraday("4h")
    s4e = b4_intraday("4h", edge=0.15)
    s4w = b4_intraday("4h", max_width=0.20)
    s1h = b4_intraday("1h")
    s1h_nd = b4_intraday_nodedupe("1h")
    sd = b4_intraday("1D")
    daily = pd.DataFrame({"B1": bb["B1"], "B2": bb["B2"], "B3": b3_votes(), "B4": b4_daily(s4)}, index=DAYS).fillna(0).astype(int)
    sec = pd.DataFrame({"B1_contra": -daily.B1, "B2_lag3": bb["B2_lag3_secondary"].reindex(DAYS).fillna(0).astype(int),
                        "B3_sym": b3_votes(sym=True), "B4_1D": b4_daily(sd), "B4_1h": b4_daily(s1h), "B4_1h_no_dedupe": b4_daily(s1h_nd),
                        "B4_edge15": b4_daily(s4e), "B4_width20": b4_daily(s4w), "B5_etf_P2": b5_votes()}, index=DAYS)
    intr = {"B4": s4, "B4_1D": sd, "B4_1h": s1h, "B4_1h_no_dedupe": s1h_nd, "B4_edge15": s4e, "B4_width20": s4w}
    return daily, sec, intr


# ---------------------------------------------------------------- статистика
def t_counted_B(diff):
    """База B: меньшее по модулю из недельной (как REG2: меньшая из простой и NW 2), t_main (дни, NW 10) и недельных
    сумм отклонений (NW 2); положительно только если все три > 0."""
    x = pd.Series(diff).dropna()
    if len(x) < 5:
        return dict(n_days=int(len(x)), mean=float(x.mean()) if len(x) else float("nan"), t_counted=float("nan"))
    wm, wn, wsd, tw = K.block_t(x.to_numpy(), K.week_key(pd.Series(x.index)), lag=2, conservative=True)
    c = REG.t_counted(x)
    ts = [tw, c["t_main"], c["t_week_blocks_nw2"]]
    ok = all(t == t for t in ts)
    tc = (min(abs(t) for t in ts) * (1 if all(t > 0 for t in ts) else -1)) if ok else float("nan")
    return dict(mean=float(x.mean()), n_days=int(len(x)), week_mean=wm, n_weeks=wn, t_week=tw, t_main=c["t_main"],
                t_weeksum=c["t_week_blocks_nw2"], t_counted=tc, mde_R=K.mde(wsd, wn, 3.84) if wn > 2 else None)


def t_counted_S(diff):
    x = pd.Series(diff).dropna()
    if len(x) < 5:
        return dict(n_days=int(len(x)), mean=float(x.mean()) if len(x) else float("nan"), t_counted=float("nan"))
    tm = K.nw_t(x.to_numpy(), LAG_S)
    se2, _ = REG.week_block_se(x, lag=2)
    tws = float(x.mean() / se2) if se2 and se2 > 0 else float("nan")
    ok = tm == tm and tws == tws
    tc = (min(abs(tm), abs(tws)) * (1 if (tm > 0 and tws > 0) else -1)) if ok else float("nan")
    sd = float(x.std(ddof=1))
    return dict(mean=float(x.mean()), n_days=int(len(x)), t_main=tm, t_weeksum=tws, t_counted=tc,
                mde_R=K.mde(sd, len(x), 3.84))


def p_one(t):
    return float(1 - stats.norm.cdf(t)) if t == t else 1.0


# ---------------------------------------------------------------- база B
TEXT_INFO = {}


def base_B_rows(synth):
    cols = ["d_univ", "d_tradable", "dy_tb_L_s10_t30_h5d", "dy_tb_S_s10_t30_h5d"]
    D = K.load_daily(cols)
    U = D[(D.u_main == 1) & (D.date <= P2_END)][["sym", "date", "dy_tb_L_s10_t30_h5d", "dy_tb_S_s10_t30_h5d"]].copy()
    if synth is not None:
        rng = np.random.default_rng(int(synth) + 21)
        U["dy_tb_L_s10_t30_h5d"] = rng.normal(-0.05, 1.3, len(U))
        U["dy_tb_S_s10_t30_h5d"] = rng.normal(-0.05, 1.3, len(U))
    if os.environ.get("REG2_TEXT") == "1":
        # после сверки 05.12 (штаб, аудит п. 1–2): (1) голос дня D (известен к 00:00 D) — к строке панели D − 1 (вход
        # 00:00 D), как в REG; ключ дня = D. (2) строки с обрезанным сроком исхода (h5d за концом данных 30.11.2026:
        # строки 26–30.11) — вне главной строки (общее правило п. 1). Значения исходов для отбора не читаются.
        cut = U.date >= pd.Timestamp("2026-11-26")
        TEXT_INFO.update(truncated_rows=int(cut.sum()),
                         truncated_rows_empty=int((cut & U.dy_tb_L_s10_t30_h5d.isna() & U.dy_tb_S_s10_t30_h5d.isna()).sum()))
        U = U[~cut].copy()
        U["date"] = U.date + pd.Timedelta(days=1)
    return U


def eval_B(U, vote):
    x = U.join(vote.rename("v"), on="date")
    x = x[x.v != 0]
    if not len(x):
        return {"n_days": 0}
    x = x.assign(w=np.where(x.v == 1, x.dy_tb_L_s10_t30_h5d, x.dy_tb_S_s10_t30_h5d),
                 a=np.where(x.v == 1, x.dy_tb_S_s10_t30_h5d, x.dy_tb_L_s10_t30_h5d))
    day = x.groupby("date").agg(w=("w", "mean"), a=("a", "mean"))
    day["diff"] = day.w - day.a
    per = K.period_of(day.index)
    out = {"all": t_counted_B(day["diff"]), "P1": t_counted_B(day["diff"][per == "P1"]),
           "P2": t_counted_B(day["diff"][per == "P2"]), "with_R": float(day.w.mean()), "against_R": float(day.a.mean())}
    top3 = x.groupby("sym").w.sum().nlargest(3).index.tolist()
    y = x[~x.sym.isin(top3)].groupby("date").agg(w=("w", "mean"), a=("a", "mean"))
    out["no_top3"] = dict(coins=top3, diff=float((y.w - y.a).mean()))
    out["by_side"] = {str(s): float(day["diff"][vote.reindex(day.index) == s].mean()) for s in (1, -1)}
    return out


# ---------------------------------------------------------------- база S и плацебо
def load_signals(synth):
    cols = ["uid", "kind", "symbol", "direction", "t_decision", "entry_time"] + ([] if synth is not None else ["R_net"])
    s = pq.read_table(SET, columns=cols, filters=[("kind", "in", ["real", "rejected", "shadow_rr", "placebo"])]).to_pandas()
    s = s[s.entry_time.notna()]
    s["date"] = pd.to_datetime(s.t_decision, unit="ms").dt.normalize()
    s = s[s.date <= P2_END]
    if synth is not None:
        s["R_net"] = np.random.default_rng(int(synth) + 22).normal(-0.06, 1.7, len(s))
    s = s[s.R_net.notna()]
    s["d"] = np.where(s.direction == "long", 1, -1)
    sig = s[s.kind != "placebo"].copy()
    pla = s[s.kind == "placebo"].copy()
    return sig, pla


def load_u7(sig, synth):
    t = pq.read_table(PU7, columns=["uid", "row", "draw", "t_entry", "R_net"], filters=[("row", "==", "u7")]).to_pandas()
    if synth is not None:
        t["R_net"] = np.random.default_rng(int(synth) + 23).normal(-0.12, 1.7, len(t))
    m = sig[["uid", "symbol", "d"]].drop_duplicates("uid")
    t = t.merge(m, on="uid", how="inner")
    t["t_decision"] = t.t_entry
    t["date"] = pd.to_datetime(t.t_entry, unit="ms").dt.normalize()
    t = t[t.date <= P2_END]
    return t


def vote_at(g, vote_daily, intraday=None, shift_days=0):
    """Голос на запись: дневной на 00:00 UTC дня записи или внутридневной (последний закрытый бар ≤ t)."""
    if intraday is None:
        v = vote_daily.copy()
        v.index = v.index + pd.Timedelta(days=shift_days)
        return v.reindex(g.date).fillna(0).astype(int).to_numpy()
    s = intraday.copy()
    s.index = s.index + pd.Timedelta(days=shift_days)
    t = pd.to_datetime(g.t_decision.astype("int64"), unit="ms")
    pos = s.index.searchsorted(t, side="right") - 1
    out = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], 0)
    return out.astype(int)


def eval_S(g, v, alts_only=False):
    x = g.assign(v=v)
    if alts_only:
        x = x[x.symbol != "BTCUSDT"]
    x = x[x.v != 0]
    if not len(x):
        return {"n_days": 0}
    x = x.assign(side=np.where(x.d == x.v, "w", "a"))
    u = x.groupby(["symbol", "d", "date", "side"]).R_net.mean().reset_index()
    day = u.groupby(["date", "side"]).R_net.mean().unstack()
    day = day.dropna(subset=[c for c in ("w", "a") if c in day]) if {"w", "a"} <= set(day.columns) else day.iloc[0:0]
    if not len(day):
        return {"n_days": 0}
    day["diff"] = day.w - day.a
    per = K.period_of(day.index)
    out = {"all": t_counted_S(day["diff"]), "P1": t_counted_S(day["diff"][per == "P1"]),
           "P2": t_counted_S(day["diff"][per == "P2"]), "with_R": float(day.w.mean()), "against_R": float(day.a.mean()),
           "n_units": int(len(u))}
    top3 = u[u.side == "w"].groupby("symbol").R_net.sum().nlargest(3).index.tolist()
    y = u[~u.symbol.isin(top3)].groupby(["date", "side"]).R_net.mean().unstack()
    out["no_top3"] = dict(coins=top3, diff=float((y.get("w") - y.get("a")).mean()) if {"w", "a"} <= set(y.columns) else float("nan"))
    return out


# ---------------------------------------------------------------- критерии
def passes(r):
    a = r.get("all", {})
    return bool(a.get("mean", -9) >= MIN_DIFF and (a.get("t_counted") or 0) > T_PASS)


def verdict(main, placebo):
    a = main.get("all", {})
    p1, p2 = main.get("P1", {}).get("mean", float("nan")), main.get("P2", {}).get("mean", float("nan"))
    pl = placebo.get("all", {}).get("mean", float("nan"))
    cond = dict(diff_ge_005=bool(a.get("mean", -9) >= MIN_DIFF), t_gt_3=bool((a.get("t_counted") or 0) > T_PASS),
                same_sign_P1_P2=bool(p1 == p1 and p2 == p2 and np.sign(p1) == np.sign(p2) == np.sign(a.get("mean", 0))),
                no_top3_same_sign=bool(np.sign(main.get("no_top3", {}).get("diff", float("nan"))) == np.sign(a.get("mean", 0))),
                gt_placebo=bool(pl == pl and a.get("mean", -9) > pl))
    return cond, bool(all(cond.values()))


def holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, ok = len(items), {}, True
    for i, (k, v) in enumerate(items):
        thr = 0.05 / (m - i)
        ok = ok and v <= thr
        out[k] = dict(p=v, thr=thr, pass_holm=bool(ok))
    return out


def shares(daily):
    out = {}
    for c in daily:
        v = daily[c]
        out[c] = {p: dict(nonzero=float((v[(v.index >= a) & (v.index <= z)] != 0).mean()))
                  for p, (a, z) in (("P1", K.P1), ("P2", K.P2))}
    return out


# ---------------------------------------------------------------- H-BG-6
def boot_4w(d1, d2, n=5000, seed=6):
    """Разница REG′ − REG в среднем разрыве «за − против» базы B; бутстрэп блоками по 4 недели (по суммам и числам дней)."""
    rng = np.random.default_rng(seed)
    def agg(d):
        g = d.groupby(K.week_key(pd.Series(d.index)) // 1)["diff"]
        return g.sum(), g.count()
    s1, c1 = agg(d1); s2, c2 = agg(d2)
    W = s1.index.union(s2.index).sort_values()
    s1, c1, s2, c2 = (z.reindex(W).fillna(0).to_numpy() for z in (s1, c1, s2, c2))
    nb = int(math.ceil(len(W) / 4))
    starts = np.arange(0, len(W) - 3)
    obs = s1.sum() / max(c1.sum(), 1) - s2.sum() / max(c2.sum(), 1)
    res = np.empty(n)
    for i in range(n):
        idx = np.concatenate([np.arange(b, b + 4) for b in rng.choice(starts, nb)])[:len(W)]
        res[i] = s1[idx].sum() / max(c1[idx].sum(), 1) - s2[idx].sum() / max(c2[idx].sum(), 1)
    return dict(obs_diff_R=float(obs), p_le0=float((res <= 0).mean()), ci90=[float(np.percentile(res, 5)), float(np.percentile(res, 95))])


def h_bg6(passed, daily, U_B):
    V = REG.votes()
    base_share = float((V.side != 0).mean())
    extra = daily[passed].reindex(V.index).fillna(0).sum(axis=1)
    S2 = V[["V1", "V2", "V3", "V4", "V5"]].sum(axis=1) + extra
    best = min(range(1, 2 + len(passed) + 5 + 1),
               key=lambda th: (abs(float(((S2 >= th) | (S2 <= -th)).mean()) - base_share), th))
    side2 = pd.Series(np.where(S2 >= best, 1, np.where(S2 <= -best, -1, 0)), index=V.index)
    def spread(side):
        x = U_B.join(side.rename("v"), on="date")
        x = x[x.v != 0]
        w = np.where(x.v == 1, x.dy_tb_L_s10_t30_h5d, x.dy_tb_S_s10_t30_h5d)
        a = np.where(x.v == 1, x.dy_tb_S_s10_t30_h5d, x.dy_tb_L_s10_t30_h5d)
        d = pd.DataFrame(dict(diff=w - a, date=x.date.to_numpy())).groupby("date")["diff"].mean().to_frame()
        return d
    d_new, d_old = spread(side2), spread(V.side)
    return dict(passed=passed, dir_threshold=int(best), share_REG=base_share, share_REGprime=float((side2 != 0).mean()),
                REGprime_diff=float(d_new["diff"].mean()), REG_diff=float(d_old["diff"].mean()),
                boot_4w=boot_4w(d_new, d_old),
                note="H-BG-6 считается на той же истории после результата REG v1.0 — смену не решает; только тень 6 недель.")


# ---------------------------------------------------------------- прогон
def run(force_bg6=False):
    synth = os.environ.get("REG2_SYNTH")
    if synth is None:
        assert os.environ.get("REG2_RUN") == "journal", "исходы только после строки журнала недели 50: REG2_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "записи недели 50: прогон не раньше 05.12 12:00 BKK (PLAN.md Р2)"
    daily, sec, intr = all_votes()
    res = {"mode": "synthetic" if synth is not None else "real", "shares_pre": shares(pd.concat([daily, sec], axis=1)),
           "header_notes": ["Условие «разница больше, чем у плацебо» для голоса режима определено слабо: плацебо-входы стоят "
                            "в другие дни, но тоже получают снос режима; сравнение базы B с разницей плацебо в базе S меряет "
                            "разные величины. Реализация — как записано; рядом описательно второе прочтение "
                            "(S_real_vs_placebo_desc: база S, real против плацебо движка). Главный отрицательный контроль — "
                            "сдвиг 90/180 (штаб спринта, 04.12, до исходов)."]}
    U_B = base_B_rows(synth)
    sig, pla = load_signals(synth)
    u7 = load_u7(sig, synth)
    res["n"] = dict(base_B_rows=int(len(U_B)), signals=int(len(sig)), placebo=int(len(pla)), u7=int(len(u7)))
    res["text_row"] = dict(on=os.environ.get("REG2_TEXT") == "1", **TEXT_INFO,
                           note="база B: голос дня D к строке D − 1 (по записи); строки 26–30.11.2026 с обрезанным сроком — вне строки")
    b0 = U_B.date.min()
    res["base_B_actual_start"] = dict(first_day=str(b0.date()), days_lost_in_P1=int((b0 - pd.Timestamp(K.P1[0])).days),
                                      note="d_age_d панели считается от первой строки панели (01.01.2021): вселенная базы B "
                                           "пуста до этой даты; починка — неделя 51 (штаб 05.12)")
    p = {}
    for f in FEATS:
        intra = intr.get(f) if f == "B4" else None
        alts = f == "B4"
        rB = eval_B(U_B, daily[f])
        rS = eval_S(sig, vote_at(sig, daily[f], intra), alts_only=alts)
        rP = eval_S(pla, vote_at(pla, daily[f], intra), alts_only=alts)
        rU = eval_S(u7, vote_at(u7, daily[f], intra), alts_only=alts)
        main = rB if MAIN_BASE[f] == "B" else rS
        cond, ok = verdict(main, rP)
        neg = {}
        for sh in (90, 180):
            nB = eval_B(U_B, daily[f].shift(sh).fillna(0).astype(int))
            nS = eval_S(sig, vote_at(sig, daily[f], intra, shift_days=sh), alts_only=alts)
            nm = nB if MAIN_BASE[f] == "B" else nS
            neg[str(sh)] = dict(main=nm.get("all"), passes=passes(nm), base_B=nB.get("all"), base_S=nS.get("all"))
        tc = main.get("all", {}).get("t_counted", float("nan"))
        p[f"H_BG_{f[1]}"] = p_one(tc)
        res[f] = dict(main_base=MAIN_BASE[f], base_B=rB, base_S=rS, placebo_engine=rP, placebo_u7_desc=rU,
                      conditions=cond, pass_before_holm=ok, neg_control=neg,
                      neg_control_ok=not any(v["passes"] for v in neg.values()), p=p[f"H_BG_{f[1]}"])
        sa, pa = rS.get("all", {}).get("mean", float("nan")), rP.get("all", {}).get("mean", float("nan"))
        res[f]["S_real_vs_placebo_desc"] = dict(real_diff=sa, placebo_diff=pa, real_minus_placebo=sa - pa)   # штаб 04.12
        if f == "B4":
            res[f]["base_B_note"] = "доля дней с голосом B4 7.6% / 9.0% (06 §условия Fable) — база B вторая, сила по числу дней"
            res[f]["base_S_top40_desc"] = "не считается: база S — все сигналы, как записано"
    res["holm"] = holm(p)
    res["verdict"] = {k: bool(res[f"B{k[-1]}"]["pass_before_holm"] and res["holm"][k]["pass_holm"]
                              and res[f"B{k[-1]}"]["neg_control_ok"]) for k in p}
    res["sprint_family_p"] = p
    # вторичные — описательно
    res["secondary"] = {}
    for c in sec.columns:
        if c == "B5_etf_P2":
            v = sec[c].where(sec.index >= pd.Timestamp("2024-01-11"), 0)
            res["secondary"][c] = dict(base_B=eval_B(U_B, v), base_S=eval_S(sig, vote_at(sig, v)))
            continue
        intra = intr.get(c)
        res["secondary"][c] = dict(base_B=eval_B(U_B, sec[c]),
                                   base_S=eval_S(sig, vote_at(sig, sec[c], intra), alts_only=c.startswith("B4")))
    passed = [f for f in FEATS if res["verdict"][f"H_BG_{f[1]}"]]
    if passed or force_bg6:
        res["H_BG_6"] = h_bg6(passed or ["B1"], daily, U_B)
        if force_bg6 and not passed:
            res["H_BG_6"]["note"] += " (ТЕСТ КОДА: принудительно на B1)"
    else:
        res["H_BG_6"] = "не считается: ни один из B1–B4 не прошёл (REG не меняется)"
    os.makedirs(f"{OUT}/reg2", exist_ok=True)
    fn = f"{OUT}/reg2/reg2_result{'_synth' + synth if synth is not None else ''}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    daily.join(sec).to_csv(f"{OUT}/reg2/reg2_votes_daily.csv")
    print(fn)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(force_bg6=os.environ.get("REG2_FORCE_BG6") == "1")
