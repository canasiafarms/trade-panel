"""SEL1 + SEL2 одним прогоном (записи 07-prereg-SEL1-v1.0.md, 18-prereg-SEL2-v1.0.md, заморожены).

Исходы считаются только после строки в журнале 07.12 (правило 00 «строки в журналах, потом прогон»):
    SEL_RUN=journal python3 -m own.sel run      # реальный R_net, не раньше 2026-12-07
    SEL_SYNTH=<seed> python3 -m own.sel run     # проверка кода: R_net НЕ читается, вместо него синтетика

Решения реализации, записанные до исходов (не меняются после):
- Единица = монета × сторона × день; R единицы = среднее R_net её сигналов из данного класса.
- «Все сигналы» = все единицы базы S (kind real, rejected, shadow_rr). «Лучше всех на 0.15R»: ряд по дням
  (среднее единиц класса дня − среднее всех единиц той же вселенной в тот же день), только дни, где есть класс;
  среднее ≥ 0.15R и t по этому ряду.
- t_main = Ньюи–Уэст по дневным средним единиц, лаг 8 (SEL1). SEL2: зачётное t = меньшее по модулю из t_main и
  t недельного ряда (неделя ISO с понедельника, значение = среднее дневных средних, пустые пропускаются, NW 2);
  оба > 0.
- Без трёх лучших монет: убираются 3 монеты с наибольшей суммой R единиц класса, знак среднего остальных.
- Без генератора: убираются сигналы генератора, единицы пересчитываются, знак.
- Лестница: группа = min(max(n_ok, 3), 7) → 3 (0–3), 4, 5, 6, 7; единица = монета × сторона × день × группа;
  наклон МНК R по группе внутри дня (дни с ≥ 2 разными группами), t по ряду наклонов NW 8.
- Контроль 1: на каждую единицу класса — случайная единица всех того же дня и стороны (с возвратом), 1 000 раз.
- Контроль 2: на каждый сигнал класса — случайный сигнал того же генератора, стороны и месяца; сигналы
  собираются в единицы класса так же; 1 000 раз. Класс выше 95-го перцентиля в обоих.
- Плацебо: строки kind = placebo, связь (run, placebo_of) ↔ (run, id); по единице — среднее плацебо её сигналов;
  разность «класс − плацебо» по единицам, у которых плацебо есть.
- p для Holm — односторонний нормальный по зачётному t; для H-SEL-2 — по меньшему из двух t (наклон, разность).
Поправки после аудита кода (19-audit-sel-code.md), до исходов, все в строгую сторону:
- S1: сдвиг режима 90/180 в SEL1 — зачётный: если класс со сдвигом проходит (среднее ≥ 0.15R и t_main > 3), H-SEL-1 не прошло.
- S2: случайные контроли SEL2 — в двух пулах (топ-40 дня d−1 и все сигналы, как SEL1); нужно выше 95-го перцентиля в обоих.
- S3: «знак без самого крупного генератора» в SEL1 — условие H-SEL-1 (плюс).
- R_net = NaN отбрасывается до единиц, число печатается.
Решения Fable 20r (H4, H6, H9), до исходов: плацебо движка остаётся зачётным; добавлено второе зачётное плацебо u7
(панель, placebo_u7.parquet, ряд u7: случайная свеча за всю историю монеты; связь по uid; R_net, не R_net_tgt_taker;
среднее 3 розыгрышей, затем по единице) — нужно > 0 у обоих. m7 — описательно. Покрытие u7 печатается (< 95% —
пометка). Геометрия u7 другая (7 дней, исходный стоп, первая цель). SEL2: t по недельным суммам отклонений (как REG v1.1)
— описательно; если зачётное t ≥ 3, а оно < 2 — пометка «неустойчиво к единице блока».
Поправка до исходов 04.12 (журнал 07.12): описательная печать «сделка дня» (01-day-trade-print-spec-v1.0.md, own/day_trade.py)
считается тем же прогоном после вердиктов, пишется в sel_day_trade.json; на вердикты не влияет.
Штаб спринта 04.12 (до исходов): прогон досрочно с 05.12 12:00 BKK (PLAN.md Р2); U1 (PLAN.md §9) — рядом с ctl_u7
печатается среднее всего класса; если знак среднего на real-подвыборке u7 другой — пометка «контроль u7 не
представителен» и «прошло» не выносится (H-SEL-1 и H-SEL2-1).
"""
import json, os, sys, datetime as dt
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy import stats
from . import common as K
from . import sel1_pre as S1

OUT = os.environ.get("OWN_OUT", S1.OUT)
SET = os.environ.get("SETUPS", S1.SET)
LAG = 8
N_DRAW = int(os.environ.get("SEL_NDRAW", "1000"))
P2_END = pd.Timestamp(K.P2[1])
PU7 = os.environ.get("SEL_PU7", "/mnt/project-files/data/panel/setups/placebo_u7/placebo_u7.parquet")
# Решение штаба спринта (PLAN.md Р2, 04.12): записи недели 50 прогоняются досрочно, с сб 05.12 12:00 BKK = 05:00 UTC.
RUN_FROM = dt.datetime(2026, 12, 5, 5, 0, tzinfo=dt.timezone.utc)
GEN = ["ash", "clarence", "ob_nf_vgt2", "ob_nf_vmax", "storyline_v2", "ict_fvg", "ict_ote", "pa_breakout", "range"]


# ---------- данные ----------
NOEXIT = {}


def load(synth=None):
    cols = ["uid", "id", "run", "kind", "strategy", "symbol", "direction", "t_decision", "placebo_of", "univ_v3_ok"]
    if synth is None:
        cols.append("R_net")
    closed_ms = int(pd.Timestamp("2026-12-01", tz="UTC").value // 10**6)
    # закрытый период с 01.12.2026: строки не читаются (фильтр при чтении); их uid — только для проверки ниже
    s = pq.read_table(f"{SET}/setups", columns=cols, filters=[("t_decision", "<", closed_ms)]).to_pandas()
    closed_uid = set(pq.read_table(f"{SET}/setups", columns=["uid"], filters=[("t_decision", ">=", closed_ms)])
                     .to_pandas().uid)
    s["date"] = pd.to_datetime(s.t_decision, unit="ms").dt.normalize()
    assert (s.date <= P2_END).all(), "строка закрытого периода прошла фильтр — расчёт остановлен"
    s["d"] = np.where(s.direction == "long", 1, -1)
    if synth is not None:
        rng = np.random.default_rng(int(synth))
        s["R_net"] = rng.normal(-0.05, 1.7, len(s))             # синтетика: исход не читается
    n_nan = int(s.R_net.isna().sum())
    print("R_net NaN отброшено:", n_nan)
    s = s[s.R_net.notna()]
    global NOEXIT
    t_ = pq.read_table(f"{SET}/setups", columns=["uid", "entry_time", "exit_time"],
                       filters=[("t_decision", "<", closed_ms)]).to_pandas()
    noexit = set(t_[t_.entry_time.notna() & t_.exit_time.isna()].uid)        # обрыв прогона движка (неделя 51)
    NOEXIT = dict(n=int(s.uid.isin(noexit).sum()), dropped=bool(os.environ.get("SEL_DROP_NOEXIT")),
                  by_kind=s[s.uid.isin(noexit)].kind.value_counts().to_dict())
    entry_closed = set(t_[t_.entry_time >= closed_ms].uid)                  # вход в закрытом периоде — вне расчёта всегда
    NOEXIT["entry_in_closed_dropped"] = int(s.uid.isin(entry_closed).sum())
    s = s[~s.uid.isin(entry_closed)]
    if os.environ.get("SEL_DROP_NOEXIT"):                                  # штаб 05.12: общее правило п. 1
        s = s[~s.uid.isin(noexit)]
    sig = s[s.kind.isin(["real", "rejected", "shadow_rr"])].copy()
    pla = s[s.kind == "placebo"][["run", "placebo_of", "R_net"]].copy()
    c1 = pd.read_parquet(f"{OUT}/sel1_conditions_pre.parquet",
                         columns=["uid", "K1", "K1_branch", "K2", "K3", "K4", "K5", "K6", "K7", "n_ok", "A"])
    c2 = pd.read_parquet(f"{OUT}/sel2_conditions_pre.parquet", columns=["uid", "K6p", "n_ok_p", "u_prev"])
    for nm, cx in (("sel1", c1), ("sel2", c2)):
        bad = cx.uid.isin(closed_uid)
        assert not bad.any(), f"{nm}_conditions_pre: {int(bad.sum())} сигнал(ов) закрытого периода (≥ 01.12.2026) — расчёт остановлен"
    sig = sig.merge(c1, on="uid", how="inner").merge(c2, on="uid", how="inner")
    sig["per"] = K.period_of(sig.date)
    sig["month"] = sig.date.dt.to_period("M").astype(str)
    sig["unit"] = sig.symbol + "|" + sig.d.astype(str) + "|" + sig.date.dt.strftime("%Y-%m-%d")
    kk = sig[["K1", "K2", "K3", "K4"]].sum(axis=1)
    sig["A2"] = (sig.K5 & sig.K6p.astype(bool) & sig.K7 & (kk >= 3)).astype(bool)       # SEL2 А″, m* = 3
    sig["A1p"] = (sig.n_ok_p == 7)                                                        # А′, описательно
    sig["u_prev"] = sig.u_prev.astype(bool)
    pu = pd.read_parquet(PU7, columns=["uid", "row", "R_net"])
    if synth is not None:
        pu["R_net"] = np.random.default_rng(int(synth) + 1).normal(-0.12, 1.7, len(pu))   # синтетика
    pu = pu.groupby(["row", "uid"]).R_net.mean()
    return sig, pla, pu


def units(g):
    """Единицы: монета × сторона × день → среднее R_net."""
    u = g.groupby("unit").agg(R=("R_net", "mean"), date=("date", "first"), d=("d", "first"),
                              symbol=("symbol", "first"), per=("per", "first"), n_sig=("R_net", "size"))
    return u


# ---------- статистика ----------
def t_main(u):
    m, n, sd, t = K.block_t(u.R, u.date, lag=LAG)
    return m, n, sd, t


def t_week(u):
    day = u.groupby("date").R.mean()
    m, n, sd, t = K.block_t(day.to_numpy(), K.week_key(pd.Series(day.index)), lag=2)
    return m, n, t


def t_counted(u):
    _, _, _, tm = t_main(u)
    _, _, tw = t_week(u)
    if not (tm == tm and tw == tw):
        return float("nan"), tm, tw
    tc = min(abs(tm), abs(tw))
    return (tc if (tm > 0 and tw > 0) else -tc), tm, tw


def p_one(t):
    return float(1 - stats.norm.cdf(t)) if t == t else 1.0


def desc(u):
    if len(u) == 0:
        return dict(n=0)
    m, n, sd, t = t_main(u)
    return dict(n=int(len(u)), mean_R=float(u.R.mean()), days=int(n), t_main=t,
                mde_R=K.mde(sd, n, 3.84) if n > 2 else None)


def no_top3(u):
    top = u.groupby("symbol").R.sum().nlargest(3).index
    r = u[~u.symbol.isin(top)]
    return dict(coins=list(top), n=int(len(r)), mean_R=float(r.R.mean()) if len(r) else float("nan"))


def vs_all(u_cls, u_all):
    a = u_cls.groupby("date").R.mean()
    b = u_all.groupby("date").R.mean().reindex(a.index)
    diff = (a - b).dropna()
    m, n, sd, t = K.block_t(diff.to_numpy(), diff.index, lag=LAG)
    # после сверки 05.12 (аудит п. 1, штаб): SEL2 п. 6 «тот же вес по единицам» — разность средних по единицам;
    # вес по дням (diff_R) печатается рядом. SEL1 вес не называет: печать обеих, слово по строгой.
    du = float(u_cls.R.mean() - u_all.R.mean()) if len(u_cls) and len(u_all) else float("nan")
    return dict(diff_R=m, diff_R_units=du, days=int(n), t_main=t)


def ladder(g, col):
    x = g.copy()
    x["grp"] = x[col].clip(lower=3, upper=7)
    x["unit_g"] = x.unit + "|" + x.grp.astype(str)
    u = x.groupby("unit_g").agg(R=("R_net", "mean"), grp=("grp", "first"), date=("date", "first"))
    slopes, flat = [], 0
    for day, gg in u.groupby("date"):
        if gg.grp.nunique() < 2:
            flat += 1
            continue
        xx = gg.grp.to_numpy(float)
        yy = gg.R.to_numpy(float)
        slopes.append((day, float(np.polyfit(xx, yy, 1)[0])))
    sl = pd.Series(dict(slopes)).sort_index()
    t = K.nw_t(sl.to_numpy(), LAG) if len(sl) > 2 else float("nan")
    by = u.groupby("grp").R.agg(["size", "mean"]).reset_index().to_dict("records")
    return dict(slope_mean=float(sl.mean()) if len(sl) else float("nan"), days_with_slope=int(len(sl)),
                share_days_flat=float(flat / max(flat + len(sl), 1)), t_slope=t, by_group=by)


# ---------- контроли ----------
def ctl_same_day_side(u_cls, u_all, rng):
    pools = {k: v.to_numpy() for k, v in u_all.groupby([u_all.date, u_all.d]).R}
    keys = list(zip(u_cls.date, u_cls.d))
    draws = np.empty(N_DRAW)
    arrs = [pools[k] for k in keys]
    for i in range(N_DRAW):
        draws[i] = np.mean([a[rng.integers(len(a))] for a in arrs])
    return dict(cls=float(u_cls.R.mean()), p95=float(np.percentile(draws, 95)), share_ge=float((draws >= u_cls.R.mean()).mean()),
                pass_=bool(u_cls.R.mean() > np.percentile(draws, 95)))


def ctl_gen_side_month(g_cls, g_all, rng):
    pools = {k: v.to_numpy() for k, v in g_all.groupby([g_all.strategy, g_all.d, g_all.month]).R_net}
    arrs = [pools[k] for k in zip(g_cls.strategy, g_cls.d, g_cls.month)]
    unit_codes, uidx = np.unique(g_cls.unit.to_numpy(), return_inverse=True)
    cls_mean = float(g_cls.groupby("unit").R_net.mean().mean())
    draws = np.empty(N_DRAW)
    cnt = np.bincount(uidx)
    for i in range(N_DRAW):
        v = np.array([a[rng.integers(len(a))] for a in arrs])
        draws[i] = (np.bincount(uidx, weights=v) / cnt).mean()
    return dict(cls=cls_mean, p95=float(np.percentile(draws, 95)), share_ge=float((draws >= cls_mean).mean()),
                pass_=bool(cls_mean > np.percentile(draws, 95)))


def ctl_pu(g_cls, pu, row):
    """Плацебо панели (u7/m7) по uid: среднее розыгрышей → по единице; разность класс − плацебо > 0."""
    pm = pu.loc[row] if row in pu.index.get_level_values(0) else pd.Series(dtype=float)
    x = g_cls[["unit", "uid", "R_net"]].copy()
    x["P"] = pm.reindex(x.uid).to_numpy()
    cov = float(x.P.notna().mean()) if len(x) else float("nan")
    cov_u = float(x.groupby("unit").P.apply(lambda v: v.notna().any()).mean()) if len(x) else float("nan")
    x = x[x.P.notna()]
    u = x.groupby("unit").agg(R=("R_net", "mean"), P=("P", "mean"))
    return dict(row=row, coverage_signals=cov, coverage_units=cov_u, coverage_flag=bool(cov_u < 0.95), n_units=int(len(u)),
                cls_R=float(u.R.mean()) if len(u) else float("nan"), placebo_R=float(u.P.mean()) if len(u) else float("nan"),
                diff=float((u.R - u.P).mean()) if len(u) else float("nan"),
                pass_=bool(len(u) and (u.R - u.P).mean() > 0))


def t_weeksum(u):
    """H9 (описательно): t по недельным суммам отклонений дневных средних (как REG v1.1), NW 2."""
    from .reg import week_block_se
    day = u.groupby("date").R.mean()
    se2, _ = week_block_se(day, lag=2)
    return float(day.mean() / se2) if se2 and se2 > 0 else float("nan")


def ctl_placebo(g_cls, pla):
    pm = pla.groupby(["run", "placebo_of"]).R_net.mean()
    x = g_cls[["unit", "run", "id", "R_net"]].copy()
    x["P"] = pm.reindex(list(zip(x.run, x.id))).to_numpy()
    x = x[x.P.notna()]
    u = x.groupby("unit").agg(R=("R_net", "mean"), P=("P", "mean"))
    return dict(n_units=int(len(u)), cls_R=float(u.R.mean()) if len(u) else float("nan"),
                placebo_R=float(u.P.mean()) if len(u) else float("nan"),
                diff=float((u.R - u.P).mean()) if len(u) else float("nan"),
                pass_=bool(len(u) and (u.R - u.P).mean() > 0))


# ---------- утверждения ----------
def claim(g_cls, g_all, pla, rng, counted, gens_drop, g_all2=None, pu=None):
    u = units(g_cls)
    ua = units(g_all)
    r = {"all": desc(u), "P1": desc(u[u.per == "P1"]), "P2": desc(u[u.per == "P2"])}
    if counted:
        tc, tm, tw = t_counted(u)
        r["t_counted"], r["t_main"], r["t_week"] = tc, tm, tw
        r["t_weeksum_desc"] = t_weeksum(u)
        r["flag_unstable_block"] = bool(tc == tc and tc >= 3 and not (r["t_weeksum_desc"] >= 2))
    else:
        tc = r["all"].get("t_main", float("nan"))
        r["t_counted"] = tc
    r["no_top3"] = no_top3(u)
    r["vs_all"] = vs_all(u, ua)
    r["by_gen"] = {k: desc(units(g_cls[g_cls.strategy == k])) for k in GEN if (g_cls.strategy == k).any()}
    r["drop_gen"] = {}
    for gname in gens_drop:
        ug = units(g_cls[g_cls.strategy != gname])
        r["drop_gen"][gname] = dict(n=int(len(ug)), mean_R=float(ug.R.mean()) if len(ug) else float("nan"))
    r["ctl_day_side"] = ctl_same_day_side(u, ua, rng)
    r["ctl_gen_side_month"] = ctl_gen_side_month(g_cls, g_all, rng)
    r["ctl_placebo"] = ctl_placebo(g_cls, pla)
    if pu is not None:
        r["ctl_u7"] = ctl_pu(g_cls, pu, "u7")
        # U1 (PLAN.md §9, Fable, до исходов): среднее класса на real-подвыборке u7 рядом со средним всего класса;
        # знаки расходятся → «контроль u7 не представителен», «прошло» не выносится
        ma = r["all"].get("mean_R", float("nan"))
        mr = r["ctl_u7"]["cls_R"]
        r["ctl_u7"]["class_mean_all"] = ma
        r["ctl_u7"]["class_mean_real_sub"] = mr
        r["ctl_u7"]["u7_representative"] = bool(ma == ma and mr == mr and np.sign(ma) == np.sign(mr))
        if not r["ctl_u7"]["u7_representative"]:
            r["ctl_u7"]["flag"] = "контроль u7 не представителен"
        r["ctl_m7_desc"] = ctl_pu(g_cls, pu, "m7")
    if g_all2 is not None:
        r["ctl_day_side_allpool"] = ctl_same_day_side(u, units(g_all2), rng)
        r["ctl_gen_side_month_allpool"] = ctl_gen_side_month(g_cls, g_all2, rng)
    r["p"] = p_one(tc)
    if counted and not (r["t_main"] > 0 and r["t_week"] > 0):
        r["p"] = 1.0          # после сверки 05.12 (штаб): запись требует оба t > 0; иначе p в семью = 1
    return r


def largest_gen(g):
    return g.groupby("strategy").unit.nunique().idxmax()


def shifted(sig_all_raw, pla, sh):
    """Класс с режимом, сдвинутым на sh дней (K1 и голос B3 в K7). Пересчёт условий из sel1_pre."""
    s = S1.load()
    s = s[s.uid.isin(sig_all_raw.uid)]
    base_reg, base_b3 = S1.reg_side, S1.b3_vote

    def rs():
        r = base_reg(); r.index = r.index + pd.Timedelta(days=sh); return r

    def b3():
        v = base_b3(); v.index = v.index + pd.Timedelta(days=sh); return v
    S1.reg_side, S1.b3_vote = rs, b3
    try:
        C, _ = S1.conditions(s)
    finally:
        S1.reg_side, S1.b3_vote = base_reg, base_b3
    C["uid"] = s.uid.to_numpy()
    return C


def run():
    synth = os.environ.get("SEL_SYNTH")
    if synth is None:
        assert os.environ.get("SEL_RUN") == "journal", "исходы только после строки журнала (недели 50): SEL_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "записи недели 50: прогон не раньше 05.12 12:00 BKK (PLAN.md Р2)"
    rng = np.random.default_rng(20261207)
    S1.OUT = OUT          # после сверки 05.12: сдвиг режима — от стороны этого прохода (reg_votes.csv в OUT), не «как построена»
    sig, pla, pu = load(synth)
    res = {"mode": "synthetic" if synth is not None else "real", "n_signals": int(len(sig)), "noexit_signals": NOEXIT,
           "header_notes": [
               "Плацебо u7 есть только у kind=real (как и плацебо движка): разность класс − u7 считается на подвыборке "
               "real-сигналов класса, cls_R в ctl_u7 — среднее этой подвыборки (аудит 19b U1, U5).",
               "Геометрия u7 другая: 7 дней, исходный стоп, первая цель, вход по рынку (Fable 20r H6).",
               "SEL2: недельное t — равновзвешенное среднее дневных средних (G3); t по недельным суммам отклонений — "
               "описательно (H9); «только строже» верно относительно t_main."]}
    allu = sig
    top40 = sig[sig.u_prev]
    # ---- SEL1 ----
    A = sig[sig.A]
    lg1 = largest_gen(A) if len(A) else None
    h1 = claim(A, allu, pla, rng, counted=False, gens_drop=[lg1] if lg1 else [], pu=pu)
    h1["largest_gen"] = lg1
    h1["pass"] = bool(h1["all"].get("mean_R", -9) >= 0.15 and (h1["t_counted"] or 0) > 3
                      and h1["P1"].get("mean_R", -9) > 0 and h1["P2"].get("mean_R", -9) > 0
                      and h1["no_top3"]["mean_R"] > 0
                      and (lg1 is None or h1["drop_gen"][lg1]["mean_R"] > 0))          # S3
    lad = ladder(sig, "n_ok")
    vs = h1["vs_all"]
    vs_p = {p: vs_all(units(A[A.per == p]), units(allu[allu.per == p])) for p in ("P1", "P2")}
    h2 = dict(ladder=lad, vs_all=vs, vs_all_by_per=vs_p,
              pass_=bool((lad["t_slope"] or 0) > 3 and lad["slope_mean"] > 0
                         and all(v["diff_R"] >= 0.15 and v["diff_R_units"] >= 0.15 for v in vs_p.values())
                         and (vs["t_main"] or 0) > 3))
    t2 = min(lad["t_slope"] if lad["t_slope"] == lad["t_slope"] else -9, vs["t_main"] if vs["t_main"] == vs["t_main"] else -9)
    h2["p"] = p_one(t2)
    res["H_SEL_1"], res["H_SEL_2"] = h1, h2
    res["SEL1_by_K1_branch"] = {b: desc(units(A[A.K1_branch == b])) for b in ("regime", "range_edge", "no")}
    # H-SEL-3 (вторичное): режим против или нет
    rs = S1.reg_side().reindex(sig.date).fillna(0).to_numpy().astype(int)
    off = sig[rs != sig.d.to_numpy()]
    res["H_SEL_3"] = dict(all=desc(units(off)), A=desc(units(off[off.A])))
    # ---- SEL2 ----
    A2 = sig[sig.A2]
    h3 = claim(A2, top40, pla, rng, counted=True, gens_drop=["clarence"], g_all2=allu, pu=pu)     # S2: оба пула
    c = h3["drop_gen"]["clarence"]
    h3["pass_conditions"] = dict(
        mean_ge_015=h3["all"].get("mean_R", -9) >= 0.15, t_counted_gt3=(h3["t_counted"] or 0) > 3,
        P1_pos=h3["P1"].get("mean_R", -9) > 0, P2_pos=h3["P2"].get("mean_R", -9) > 0,
        no_top3_pos=h3["no_top3"]["mean_R"] > 0, no_clarence_pos=c["mean_R"] > 0,
        vs_top40_ge_015=h3["vs_all"]["diff_R_units"] >= 0.15,                       # по тексту п. 6 (после сверки)
        vs_top40_ge_015_days_print=h3["vs_all"]["diff_R"] >= 0.15,
        ctl_day_side=h3["ctl_day_side"]["pass_"], ctl_gen_side_month=h3["ctl_gen_side_month"]["pass_"],
        ctl_day_side_allpool=h3["ctl_day_side_allpool"]["pass_"],
        ctl_gen_side_month_allpool=h3["ctl_gen_side_month_allpool"]["pass_"],
        ctl_placebo=h3["ctl_placebo"]["pass_"], ctl_u7=h3["ctl_u7"]["pass_"],          # H4/H6: оба плацебо
        u7_representative=h3["ctl_u7"]["u7_representative"])                          # U1 (PLAN.md §9)
    res["H_SEL2_1"] = h3
    # Holm (SEL2 G2/G3: p по зачётному t; H-SEL-1 и H-SEL-2 на t_main)
    hol = K_holm({"H_SEL_1": h1["p"], "H_SEL_2": h2["p"], "H_SEL2_1": h3["p"]})
    res["holm"] = hol
    res["verdict"] = {
        "H_SEL_1": bool(h1["pass"] and h1["ctl_day_side"]["pass_"] and h1["ctl_gen_side_month"]["pass_"]
                        and h1["ctl_placebo"]["pass_"] and h1["ctl_u7"]["pass_"] and h1["ctl_u7"]["u7_representative"]
                        and hol["H_SEL_1"]["pass_holm"]),     # сдвиг режима — ниже (S1)
        "H_SEL_2": bool(h2["pass_"] and hol["H_SEL_2"]["pass_holm"]),
        "H_SEL2_1": bool(all(h3["pass_conditions"].values()) and hol["H_SEL2_1"]["pass_holm"]),
    }
    # ---- описательное ----
    res["A1prime_desc"] = dict(all=desc(units(sig[sig.A1p])), P1=desc(units(sig[sig.A1p & (sig.per == "P1")])),
                               P2=desc(units(sig[sig.A1p & (sig.per == "P2")])),
                               by_gen={k: desc(units(sig[sig.A1p & (sig.strategy == k)])) for k in GEN})
    res["SEL2_by_K1_branch"] = {b: desc(units(A2[A2.K1_branch == b])) for b in ("regime", "range_edge", "no")}
    res["SEL2_ladder_nok_prime"] = ladder(sig, "n_ok_p")
    res["swan_univ_v3"] = {nm: {str(v): desc(units(g[g.univ_v3_ok == v])) for v in (0, 1)}
                           for nm, g in (("top40", top40), ("all", sig))}
    # контроль со сдвигом режима: SEL1 — зачётный (не проходит H-SEL-1), SEL2 — описательный (G1)
    res["regime_shift"] = {}
    for sh in (90, 180):
        C = shifted(sig, pla, sh)
        x = sig[["uid"]].merge(C[["uid", "K1", "K2", "K3", "K4", "K5", "K6", "K7"]], on="uid", how="left")
        ok7 = x[["K1", "K2", "K3", "K4", "K5", "K6", "K7"]].all(axis=1).to_numpy()
        kk = x[["K1", "K2", "K3", "K4"]].sum(axis=1).to_numpy()
        a2s = x.K5.to_numpy() & sig.K6p.astype(bool).to_numpy() & x.K7.to_numpy() & (kk >= 3)
        us = units(sig[ok7])
        ts = t_main(us)[3] if len(us) > 2 else float("nan")
        res["regime_shift"][str(sh)] = dict(
            SEL1_A=desc(us), SEL1_A_passes_H1=bool(len(us) and us.R.mean() >= 0.15 and (ts or 0) > 3),
            SEL2_A2_desc=desc(units(sig[a2s])))
    res["verdict"]["H_SEL_1_shift_ok"] = not any(v["SEL1_A_passes_H1"] for v in res["regime_shift"].values())
    res["verdict"]["H_SEL_1"] = bool(res["verdict"]["H_SEL_1"] and res["verdict"]["H_SEL_1_shift_ok"])   # S1
    os.makedirs(f"{OUT}/sel", exist_ok=True)
    fn = f"{OUT}/sel/sel_result{'_synth' + synth if synth is not None else ''}.json"
    with open(fn, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    for h in ("H_SEL_1", "H_SEL2_1"):
        c = res[h]["ctl_u7"]
        print(h, "покрытие u7: сигналов", round(c["coverage_signals"], 3), "единиц", round(c["coverage_units"], 3),
              "— ПОМЕТКА < 95%" if c["coverage_flag"] else "", "|", c.get("flag", "u7 представителен по знаку"))
    print(fn)
    # поправка до исходов (журнал 07.12): описательная печать «сделка дня», 01-day-trade-print-spec-v1.0.md
    from . import day_trade as DT
    dtp = DT.run(sig, SET, PU7, synth, sel2_pass=res["verdict"]["H_SEL2_1"])
    fn2 = f"{OUT}/sel/sel_day_trade{'_synth' + synth if synth is not None else ''}.json"
    with open(fn2, "w") as f:
        json.dump(dtp, f, ensure_ascii=False, indent=1, default=float)
    res["day_trade_print"] = dtp
    print(fn2)
    return res


def K_holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, ok = len(items), {}, True
    for i, (k, v) in enumerate(items):
        thr = 0.05 / (m - i)
        ok = ok and v <= thr
        out[k] = dict(p=v, thr=thr, pass_holm=bool(ok))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
