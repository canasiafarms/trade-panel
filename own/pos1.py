"""POS1 — «толпа на краю» по L/S Binance против входа в тот же день (запись positioning-2026-12-05/02-prereg-POS1-v1.0.md).

    POS1_SYNTH=<seed> python3 own/pos1.py run     # проверка кода: исходы НЕ читаются, вместо них синтетика
    POS1_RUN=journal  python3 own/pos1.py run     # реальные исходы: неделя 51, после строки trials_ledger

Прочтения исполнителя (до исходов; текст их не задаёт):
- «Непустой исход» в цепочке событий и у монет К1 — непусты оба исхода (L и S) главного барьера s10_t30_h5d; на счёт
  событий 2 123 / 703 / 1 420 это не влияет (проверка pre).
- Плацебо П1: другая монета выпадает, если в этот день d_univ ≠ 1, исход пуст или у неё свой флаг (p90 ≥ 0.90 или ≤ 0.10);
  пустой p90 у другой монеты — не флаг, событие остаётся (текст называет три причины выпадения). К1 — по настоящим флагам дня,
  без другой монеты; меньше 3 монет — событие в ряду H1 не идёт (как у настоящих), в ряду A идёт.
- Ряд периода: та же схема ψ, N — календарные дни периода (P1 01.12.2021–31.12.2023, P2 01.01.2024–25.11.2026).
- Флаг по d_top_vs_all — тот же p90 (rolling 90, min 60) по этой колонке, с 01.01.2023; по d_fund_pctl_1y — колонка уже
  перцентиль за год: флаг ≥ 0.90 / ≤ 0.10 напрямую.
- Режим BTC для дня решения D: rt30 строки D phase_v1.parquet (= rt30_prev дня входа D + 1, как даёт enrich).
- «Хватает на 5%»: подмножество событий H3 (одно на день и сторону входа: наибольшее |p90 − 0.5|, при равенстве — первая
  по алфавиту); среднее по сделкам, ошибка по ψ дневных средних подмножества.
- Сделки без настоящего выхода (правило штаба п. 1): исход панели с неполным сроком пуст (код −9 у tb_custom), дни D после
  25.11.2026 вне расчёта; выход по делистингу (код 2 панели) — настоящий выход, остаётся. Пустой исход = монета не событие
  и не контроль; число таких строк печатается (res["noexit_rows"]).
Свежий замер (дни с 06.12.2026) этим кодом не считается: закрытый период не открывается до точек чтения аудита.
"""
import os, sys, json, hashlib, datetime as dt
import numpy as np, pandas as pd

REC = "/mnt/project-files/reports/positioning-2026-12-05/02-prereg-POS1-v1.0.md"
REC_SHA = "15dda88635096315d63bafc39421283511f56da6cc0fc06cd86901493e337037"       # PR-20261205-90aca8d9
DAILY = "/mnt/project-files/data/panel/daily.parquet"
DAILY_SHA16 = "ab6d1138af874051"
PHASE = "/mnt/project-files/data/panel/phase_v1.parquet"
LEDGER = "/mnt/project-files/paper/out/trials_ledger.csv"
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out") + "/pos1"
RUN_FROM = dt.datetime.fromisoformat(os.environ.get("POS1_RUN_FROM", "2026-12-14T00:00:00+00:00"))   # неделя 51
D0, D1 = pd.Timestamp("2021-12-01"), pd.Timestamp("2026-11-25")
P1 = (D0, pd.Timestamp("2023-12-31"))
P2 = (pd.Timestamp("2024-01-01"), D1)
CAL = pd.date_range(D0, D1, freq="D")
N_CAL = len(CAL)                        # 1 821
LAG, LAG_FAR = 10, 15
SEED, NDRAW = 20261205, 200
HI, LO = 0.90, 0.10
GAP = 5
NEED_R = 0.25                           # +5R в месяц / 20 сделок
SYNTH = os.environ.get("POS1_SYNTH")
BAR = {"main": "s10_t30_h5d", "far": "s20_t15_h10d"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- статистика (§3)
def nw_se_psi(psi, lag):
    x = np.asarray(psi, float)
    n = len(x)
    e = x - x.mean()
    v = (e @ e) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(v, 0.0)) / np.sqrt(n))


def series_stat(ev, col, cal=CAL, lags=(LAG,), main_lag=LAG):
    """ev: событие → дата, значение col. x_d — среднее дня; x̄ — среднее x_d; ψ на календаре cal; ошибка NW Бартлетт."""
    x = ev[["date", col]].dropna()
    x = x[(x.date >= cal[0]) & (x.date <= cal[-1])]
    if not len(x):
        return dict(n_events=0, n_days=0)
    dm = x.groupby("date")[col].mean()
    n, N = len(dm), len(cal)
    xb = float(dm.mean())
    psi = np.zeros(N)
    psi[cal.get_indexer(dm.index)] = (N / n) * (dm.to_numpy() - xb)
    out = dict(est=xb, n_events=int(len(x)), n_days=int(n))
    for L in sorted(set(lags) | {main_lag}):
        se = nw_se_psi(psi, L)
        out[f"se_l{L}"] = se
        out[f"t_l{L}"] = xb / se if se > 0 else float("nan")
    out["se"], out["t"] = out[f"se_l{main_lag}"], out[f"t_l{main_lag}"]
    out["mde_t3_80"] = 3.84 * out["se"]
    return out


def per_stat(ev, col, lag=LAG):
    r = {"all": series_stat(ev, col, lags=(5, 10, 20), main_lag=lag)}
    for nm, (a, b) in (("P1", P1), ("P2", P2)):
        r[nm] = series_stat(ev, col, cal=pd.date_range(a, b, freq="D"), main_lag=lag)
    return r


# ---------------------------------------------------------------- данные (§2)
def load():
    cols = ["sym", "day", "d_univ", "d_univ100", "d_ls_acc", "d_ret_7d", "d_top_vs_all", "d_fund_pctl_1y"]
    oc = [f"dy_tb_{s}_{b}" for b in BAR.values() for s in "LS"]
    d = pd.read_parquet(DAILY, columns=cols + oc)
    d["date"] = pd.to_datetime(d.day, unit="ms")
    d = d.sort_values(["sym", "date"]).reset_index(drop=True)
    assert d.date.max() < pd.Timestamp("2026-12-01"), "строка закрытого периода в панели"
    for b in BAR:
        for s in "LS":
            c = f"dy_tb_{s}_{BAR[b]}"
            d[f"ok_{s}_{b}"] = d[c].notna()                       # пустота исхода известна до исхода (срок/данные)
            if SYNTH is not None:
                rng = np.random.default_rng(int(SYNTH) + (1 if s == "L" else 2) + (10 if b == "far" else 0))
                d[c] = np.where(d[c].notna(), rng.normal(-0.06, 1.18, len(d)), np.nan)
    for b in BAR:
        d[f"ok_{b}"] = d[f"ok_L_{b}"] & d[f"ok_S_{b}"]
    g = d.groupby("sym")
    d["p90"] = g.d_ls_acc.transform(lambda s: s.rolling(90, min_periods=60).rank(pct=True))
    d["p90_top"] = g.d_top_vs_all.transform(lambda s: s.rolling(90, min_periods=60).rank(pct=True))
    ph = pd.read_parquet(PHASE, columns=["day", "rt30"])
    ph["date"] = pd.to_datetime(ph.day, unit="ms") if np.issubdtype(ph.day.dtype, np.number) else pd.to_datetime(ph.day)
    d["reg"] = d.date.map(ph.set_index("date").rt30)
    return d


def flags(d, col="p90", hi=HI, lo=LO, start=D0):
    f = np.where(d[col] >= hi, 1, np.where(d[col] <= lo, -1, 0))
    f = np.where(d[col].isna() | (d.date < start), 0, f)
    return pd.Series(f, index=d.index)


def events(d, flag, univ="d_univ", bar="main", start=D0):
    """Цепочка по монете: флаговые дни с univ = 1, определённым признаком и непустым исходом; следующее — не раньше D + 5."""
    m = (flag != 0) & (d[univ] == 1) & d[f"ok_{bar}"] & (d.date >= start) & (d.date <= D1)
    x = d.loc[m, ["sym", "date"]].assign(flag=flag[m].to_numpy(), idx=d.index[m])
    keep = []
    for s, g in x.groupby("sym", sort=False):
        last = None
        for i, t in zip(g.idx.to_numpy(), g.date.to_numpy()):
            if last is None or (t - last) >= np.timedelta64(GAP, "D"):
                keep.append(i)
                last = t
    return x.set_index("idx").loc[keep].reset_index()


def k1_table(d, flag, univ="d_univ", bar="main", col="p90"):
    """Монеты без перекоса по дням: d_univ = 1, признак определён, 0.10 < p90 < 0.90, непустой исход той же стороны."""
    m = (d[univ] == 1) & d[col].notna() & (flag == 0) & (d.date >= D0) & (d.date <= D1)
    return d.loc[m, ["sym", "date", "d_ret_7d", f"dy_tb_L_{BAR[bar]}", f"dy_tb_S_{BAR[bar]}",
                     f"ok_L_{bar}", f"ok_S_{bar}"]].copy()


def attach(ev, d, k1, bar="main", exclude=None):
    """Исходы события (с толпой / против), К1 (среднее той же стороны, число монет) и К2 (монета по ближайшему d_ret_7d)."""
    L, S = f"dy_tb_L_{BAR[bar]}", f"dy_tb_S_{BAR[bar]}"
    src = ev["src_idx"] if "src_idx" in ev else ev["idx"]
    e = ev.copy()
    e["withR"] = np.where(e.flag == 1, d.loc[src, L].to_numpy(), d.loc[src, S].to_numpy())
    e["agR"] = np.where(e.flag == 1, d.loc[src, S].to_numpy(), d.loc[src, L].to_numpy())
    e["ret7"] = d.loc[src, "d_ret_7d"].to_numpy()
    e["src_sym"] = d.loc[src, "sym"].to_numpy()
    kg = {t: g for t, g in k1.groupby("date")}
    cw, ca, cn, k2w, k2d = [], [], [], [], []
    for t, fl, ss, r7 in zip(e.date, e.flag, e.src_sym, e.ret7):
        g = kg.get(t)
        if g is not None and exclude is not None:
            g = g[g.sym != ss]
        if g is None or not len(g):
            cw.append(np.nan); ca.append(np.nan); cn.append(0); k2w.append(np.nan); k2d.append(np.nan)
            continue
        side_w, side_a = (L, S) if fl == 1 else (S, L)
        okw = g[f"ok_{'L' if fl == 1 else 'S'}_{bar}"]
        oka = g[f"ok_{'S' if fl == 1 else 'L'}_{bar}"]
        gw, ga = g[okw], g[oka]
        cw.append(gw[side_w].mean() if len(gw) else np.nan)
        ca.append(ga[side_a].mean() if len(ga) else np.nan)
        cn.append(int(len(gw)))
        gk = gw[gw.d_ret_7d.notna()]
        if len(gk) and r7 == r7:
            dd = (gk.d_ret_7d - r7).abs()
            j = gk.assign(dd=dd).sort_values(["dd", "sym"]).iloc[0]
            k2w.append(j[side_w]); k2d.append(abs(j.d_ret_7d - r7))
        else:
            k2w.append(np.nan); k2d.append(np.nan)
    e["c_with"], e["c_ag"], e["k1_n"], e["k2_with"], e["k2_dist"] = cw, ca, cn, k2w, k2d
    e["W"] = np.where(e.k1_n >= 3, e.withR - e.c_with, np.nan)      # H1: К1 из 3 и более монет
    e["H2"] = np.where(e.k1_n >= 3, e.agR - e.c_ag, np.nan)
    e["WK2"] = np.where(e.k1_n >= 3, e.withR - e.k2_with, np.nan)
    e["A"] = e.agR
    return e


# ---------------------------------------------------------------- плацебо
def quarter_perms(d, rng):
    u = d[(d.d_univ == 1) & d.p90.notna() & (d.date >= D0) & (d.date <= D1)]
    out = {}
    for q, g in u.groupby(u.date.dt.to_period("Q"), sort=True):
        syms = sorted(g.sym.unique())
        perm = list(rng.permutation(syms))
        m = dict(zip(syms, perm))
        for s in syms:                                         # как code/power_pos1.py: обмен с соседом
            if m[s] == s:
                j = syms[(syms.index(s) + 1) % len(syms)]
                m[s], m[j] = m[j], m[s]
        out[q] = m
    return out


def placebo_p1(d, ev, flag, k1):
    rng = np.random.default_rng(SEED)
    key = pd.Series(d.index, index=pd.MultiIndex.from_arrays([d.sym, d.date]))
    t_W, t_A, drops = [], [], []
    evq = ev.assign(q=ev.date.dt.to_period("Q"))
    for _ in range(NDRAW):
        P = quarter_perms(d, rng)
        sym2 = [P.get(q, {}).get(s) for s, q in zip(evq.sym, evq.q)]
        idx2 = [key.get((s2, t)) if s2 is not None else None for s2, t in zip(sym2, evq.date)]
        ok = []
        for i2 in idx2:
            ok.append(i2 is not None and d.at[i2, "d_univ"] == 1 and bool(d.at[i2, "ok_main"]) and flag.at[i2] == 0)
        ok = np.array(ok, bool)
        drops.append(int((~ok).sum()))
        e2 = evq[ok].copy()
        e2["src_idx"] = np.array([i for i, o in zip(idx2, ok) if o], dtype=np.int64)
        e2 = attach(e2, d, k1, exclude=True)
        t_W.append(series_stat(e2, "W").get("t", np.nan))
        t_A.append(series_stat(e2, "A").get("t", np.nan))
    tW, tA = np.array(t_W, float), np.array(t_A, float)
    return dict(draws=NDRAW, dropped_median=float(np.median(drops)), dropped_max=int(max(drops)),
                W=dict(t_p1=float(np.percentile(tW[np.isfinite(tW)], 1, method="linear")),
                       t_median=float(np.median(tW)), abs_t_median=float(np.median(np.abs(tW)))),
                A=dict(t_p99=float(np.percentile(tA[np.isfinite(tA)], 99, method="linear")),
                       t_median=float(np.median(tA)), abs_t_median=float(np.median(np.abs(tA)))))


def placebo_p2(d, ev, flag, k1, shift):
    key = pd.Series(d.index, index=pd.MultiIndex.from_arrays([d.sym, d.date]))
    t2 = ev.date + pd.Timedelta(days=shift)
    idx2 = [key.get((s, t)) for s, t in zip(ev.sym, t2)]
    ok = np.array([i is not None and D0 <= t <= D1 and d.at[i, "d_univ"] == 1 and bool(d.at[i, "ok_main"])
                   and flag.at[i] == 0 for i, t in zip(idx2, t2)], bool)
    e2 = ev[ok].copy()
    e2["date"] = t2[ok].to_numpy()
    e2["src_idx"] = np.array([i for i, o in zip(idx2, ok) if o], dtype=np.int64)
    e2 = attach(e2, d, k1)
    return dict(shift=shift, n=int(ok.sum()), dropped=int((~ok).sum()), W=series_stat(e2, "W"), A=series_stat(e2, "A"))


# ---------------------------------------------------------------- решения (§6)
def decide(H1, H3, K2, pl1, pl2, H2, enough):
    W, A = H1["all"], H3["all"]
    pl_W = pl1["W"]["abs_t_median"] > 1 or all(abs(p["W"].get("t", 0)) > 2 for p in pl2)
    pl_A = pl1["A"]["abs_t_median"] > 1 or all(abs(p["A"].get("t", 0)) > 2 for p in pl2)
    k2 = K2["all"]
    c = dict(W_le_m005=W["est"] <= -0.05, t_lt_m3=W["t"] < -3, P1_neg=H1["P1"].get("est", 0) < 0,
             P2_neg=H1["P2"].get("est", 0) < 0, K2_neg_t_lt_m2=(k2.get("est", 0) < 0 and k2.get("t", 0) < -2),
             below_placebo_p1=W["t"] < pl1["W"]["t_p1"])
    all_but_k2 = all(v for k, v in c.items() if k != "K2_neg_t_lt_m2")
    near0 = W["est"] - 1.645 * W["se"] > -0.05
    if all(c.values()) and not pl_W:
        r1 = (1, "все условия H1 выполнены: флаг «с толпой» — кандидат в запрет (метка в тени, свежий замер)")
    elif pl_W:
        r1 = (2, "не знаем: метод завышает значимость (сработало плацебо)")
    elif all_but_k2 and abs(k2.get("est", 0)) < abs(W["est"]) / 2 and (k2.get("est", 0) - 1.645 * k2.get("se", 0)) > W["est"]:
        r1 = (3, "эффект — прошлый ход монеты, не толпа")
    elif all_but_k2:
        r1 = (4, "не знаем: контроли расходятся")
    elif near0:
        r1 = (5, "запрет по L/S на дневном шаге не нужен")
    else:
        r1 = (6, "не знаем: ждать свежий замер")
    c3 = dict(A_pos=A["est"] > 0, t_gt3=A["t"] > 3, P1_pos=H3["P1"].get("est", 0) > 0, P2_pos=H3["P2"].get("est", 0) > 0,
              crowd_long_pos=H3["crowd_long"].get("est", 0) > 0, crowd_short_pos=H3["crowd_short"].get("est", 0) > 0,
              above_placebo_p99=A["t"] > pl1["A"]["t_p99"], placebo_not_fired=not pl_A)
    h3_pass = all(c3.values())
    h2_pos = H2["all"].get("est", 0) > 0
    if h3_pass and h2_pos and enough == "хватает":
        r3 = (1, "кандидат в источник цели: строка тени, свежий замер")
    elif h3_pass and h2_pos:
        r3 = (2, "кандидат: строка тени, свежий замер, без слов о цели")
    elif h3_pass:
        r3 = (3, "плюс даёт фон рынка, не толпа: в тень не идёт")
    elif A["est"] + 1.645 * A["se"] < 0.05:
        r3 = (4, "вход против толпы как источник прибыли закрыт для этого определения")
    else:
        r3 = (5, "не знаем")
    closed = r1[0] == 5 and r3[0] == 4
    return dict(H1_conditions=c, H1_placebo_fired=pl_W, H1_near_zero_or_above=bool(near0), H1_row=r1,
                H1_word="прошло по записи" if r1[0] == 1 else "не прошло",
                H3_conditions=c3, H3_placebo_fired=pl_A, H3_row=r3, H3_word="прошло по записи" if h3_pass else "не прошло",
                path_closed=closed)


def enough_5pct(ev, col="A", score="p90"):
    e = ev.dropna(subset=[col]).copy()
    e["side_in"] = -e.flag
    e["key"] = (e[score] - 0.5).abs()
    e = e.sort_values(["date", "side_in", "key", "sym"], ascending=[True, True, False, True])
    sub = e.drop_duplicates(["date", "side_in"], keep="first")
    st = series_stat(sub, col)
    mean_tr = float(sub[col].mean())
    lo, hi = mean_tr - 1.645 * st["se"], mean_tr + 1.645 * st["se"]
    w = "хватает" if lo >= NEED_R else ("не хватает" if hi < NEED_R else "не различить")
    months = N_CAL / 30.44
    return dict(n=int(len(sub)), per_month=len(sub) / months, mean_per_trade=mean_tr, se_psi=st["se"],
                lo95=lo, hi95=hi, need=NEED_R, word=w)


# ---------------------------------------------------------------- прогон
def block(d, flag, univ="d_univ", bar="main", col="p90", lag=LAG, start=D0, full=False):
    ev = events(d, flag, univ=univ, bar=bar, start=start)
    ev["p90"] = d.loc[ev.idx, col].to_numpy()
    k1 = k1_table(d, flag, univ=univ, bar=bar, col=col)
    e = attach(ev, d, k1, bar=bar)
    r = dict(n_events=int(len(e)), n_H1=int(e.W.notna().sum()),
             H1=per_stat(e, "W", lag), H2=per_stat(e, "H2", lag), H3=per_stat(e, "A", lag), K2=per_stat(e, "WK2", lag))
    for nm, fl in (("crowd_long", 1), ("crowd_short", -1)):
        r["H3"][nm] = series_stat(e[e.flag == fl], "A", main_lag=lag)
        r["H1"][nm] = series_stat(e[e.flag == fl], "W", main_lag=lag)
    if full:
        return r, e, k1
    return r


def pre():
    """Счёт до исходов: события, К1 ≥ 3, дни, монеты — сверка с §2 (2 123 / 703 / 1 420; 1 172 / 951; 2 021)."""
    d = load()
    f = flags(d)
    ev = events(d, f)
    k1 = k1_table(d, f)
    cnt = k1[k1.ok_L_main & k1.ok_S_main].groupby("date").size()
    n3 = int((ev.date.map(cnt).fillna(0) >= 3).sum())
    same = ev.groupby(["date", "flag"]).size()
    r = dict(events=int(len(ev)), P1=int((ev.date <= P1[1]).sum()), P2=int((ev.date >= P2[0]).sum()),
             crowd_long=int((ev.flag == 1).sum()), crowd_short=int((ev.flag == -1).sum()),
             flag_days=int(d[(f != 0) & (d.d_univ == 1) & (d.date >= D0) & (d.date <= D1)].date.nunique()),
             coins=int(ev.sym.nunique()), events_k1_ge3=n3,
             events_more_than_2_same_day_side=int(ev.set_index(["date", "flag"]).index.map(same).to_series().gt(2).sum()))
    print(json.dumps(r, ensure_ascii=False))
    return r


def run():
    assert sha(REC) == REC_SHA, "запись POS1 изменилась после заморозки"
    assert sha(DAILY).startswith(DAILY_SHA16), "панель не та (sha256 ab6d1138…)"
    if SYNTH is None:
        assert os.environ.get("POS1_RUN") == "journal", "исходы только с POS1_RUN=journal"
        assert dt.datetime.now(dt.timezone.utc) >= RUN_FROM, "POS1: прогон не раньше недели 51"
        assert REC_SHA in open(LEDGER, encoding="utf-8").read(), "нет строки POS1 в trials_ledger с sha256 записи"
    d = load()
    f = flags(d)
    main, ev, k1 = block(d, f, full=True)
    res = dict(mode="synthetic" if SYNTH else "real", record_sha256=sha(REC), daily_sha16=DAILY_SHA16, N_cal=N_CAL)
    win = (d.d_univ == 1) & (d.date >= D0) & (d.date <= D1)
    res["noexit_rows"] = dict(univ_rows=int(win.sum()), outcome_empty=int((win & ~d.ok_main).sum()),
                              rows_after_D1_dropped=int(((d.d_univ == 1) & (d.date > D1)).sum()))
    res["first_line_mde"] = {k: main[k]["all"].get("mde_t3_80") for k in ("H1", "H3", "K2", "H2")}
    res["main"] = main
    k2d = ev.k2_dist.dropna()
    res["K2_dist"] = dict(n=int(len(k2d)), median=float(k2d.median()) if len(k2d) else None,
                          p90=float(k2d.quantile(0.9)) if len(k2d) else None)
    pl1 = placebo_p1(d, ev, f, k1)
    pl2 = [placebo_p2(d, ev, f, k1, s) for s in (45, -45)]
    res["placebo_P1"], res["placebo_P2"] = pl1, pl2
    en = enough_5pct(ev)
    res["enough_5pct"] = en
    res["decision"] = decide(main["H1"], main["H3"], main["K2"], pl1, pl2, main["H2"], en["word"])
    # ---- обязательная печать
    P = {}
    ev["year"] = ev.date.dt.year
    P["by_year"] = {int(y): dict(H1=series_stat(g, "W", cal=pd.date_range(max(D0, pd.Timestamp(f"{y}-01-01")),
                                                                          min(D1, pd.Timestamp(f"{y}-12-31")))),
                                 H3=series_stat(g, "A", cal=pd.date_range(max(D0, pd.Timestamp(f"{y}-01-01")),
                                                                          min(D1, pd.Timestamp(f"{y}-12-31")))))
                    for y, g in ev.groupby("year")}
    u = d[(d.d_univ == 1) & d.ok_main & (d.date >= D0) & (d.date <= D1)]
    P["by_btc_regime"] = {}
    for rg in (1, 0, -1):
        g = ev[ev.date.map(d.drop_duplicates("date").set_index("date").reg) == rg]
        uu = u[u.reg == rg]
        P["by_btc_regime"][str(rg)] = dict(n=int(len(g)), H1_est=float(g.W.mean()) if len(g) else None,
                                           H3_est=float(g.A.mean()) if len(g) else None,
                                           all_coins_long=float(uu[f"dy_tb_L_{BAR['main']}"].mean()) if len(uu) else None,
                                           all_coins_short=float(uu[f"dy_tb_S_{BAR['main']}"].mean()) if len(uu) else None)
    P["d_univ100"] = {k: v["all"] for k, v in block(d, f, univ="d_univ100").items() if k in ("H1", "H3")}
    P["far_stop_s20_t15_h10d"] = {k: v["all"] for k, v in block(d, f, bar="far", lag=LAG_FAR).items() if k in ("H1", "H3")}
    for hi, lo in ((0.95, 0.05), (0.80, 0.20)):
        P[f"thr_{hi}_{lo}"] = {k: v["all"] for k, v in block(d, flags(d, hi=hi, lo=lo)).items() if k in ("H1", "H3")}
    ft = flags(d, col="p90_top", start=pd.Timestamp("2023-01-01"))
    P["flag_top_vs_all_from2023"] = {k: v["all"] for k, v in block(d, ft, col="p90_top", start=pd.Timestamp("2023-01-01")).items()
                                     if k in ("H1", "H3")}
    ff = flags(d, col="d_fund_pctl_1y")
    P["flag_fund_pctl_1y"] = {k: v["all"] for k, v in block(d, ff, col="d_fund_pctl_1y").items() if k in ("H1", "H3")}
    top_at = ft.loc[ev.idx].to_numpy()
    P["H1_crowd_and_top_agree"] = series_stat(ev[top_at == ev.flag.to_numpy()], "W")
    P["H1_crowd_and_top_differ"] = series_stat(ev[top_at != ev.flag.to_numpy()], "W")
    same = ev.groupby(["date", "flag"]).size()
    P["share_events_more_than_2_same_day_side"] = float(ev.set_index(["date", "flag"]).index.map(same).to_series().gt(2).mean())
    res["prints"] = P
    os.makedirs(OUT, exist_ok=True)
    tag = f"_synth{SYNTH}" if SYNTH else ""
    fn = f"{OUT}/pos1_result{tag}.json"
    json.dump(res, open(fn, "w"), ensure_ascii=False, indent=1, default=float)
    ev.drop(columns=["year"]).to_csv(f"{OUT}/pos1_events{tag}.csv", index=False)
    print(fn)
    return res


if __name__ == "__main__":
    {"pre": pre, "run": run}[sys.argv[1]]()
