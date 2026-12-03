"""REG — модель режима (запись до прогона, раздел REG). Равные голоса, без обучения.

    python -m own.reg votes      # только признаки и голоса (без исходов) — можно до заморозки
    python -m own.reg run        # исходы и критерии — только после заморозки v1.0
"""
import json, math, os, sys
import numpy as np, pandas as pd
from . import common as K

NAS = "/mnt/project-files/research/macro/data/NAS100_D.parquet"
K15 = os.environ.get("PAPER_CACHE", "/home/user/paper_cache") + "/k15"
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")

TH_BR_UP, TH_BR_DN = 0.60, 0.40          # V3
TH_FUND_HI, TH_FUND_LO = 0.90, 0.10      # V4, перцентиль 90 дней
TH_LS_HI, TH_LS_LO = 0.80, 0.20          # V5, перцентиль 90 дней
TH_NAS_DD20, TH_NAS_DAY = -0.05, -0.02   # V6
TH_RV_PCTL = 0.90                        # V7
DIR_TH = 2                               # |S| >= 2 -> сторона


def _rank_pct(s, win, minp):
    return s.rolling(win, min_periods=minp).rank(pct=True)


def btc_struct_4h():
    """Структура BTC на 4h (как panel.nb.structure, пивоты ±2) на закрытии дня d: последний 4h-бар, закрытый к
    00:00 UTC дня d+1, то есть бар с открытием d 20:00."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from panel import nb
    k = pd.read_pickle(f"{K15}/BTCUSDT.pkl")
    k.index = pd.to_datetime(k.index, unit="ms")
    h4 = k.resample("4h", label="left", closed="left").agg({"h": "max", "l": "min"}).dropna()
    st = pd.Series(nb.structure(h4["h"].to_numpy(float), h4["l"].to_numpy(float), 2), index=h4.index)
    st = st[st.index.hour == 20]
    st.index = st.index.normalize()
    return st


def nas_flags():
    n = pd.read_parquet(NAS)
    n.index = pd.to_datetime(n.index).tz_convert("UTC").tz_localize(None)
    # бар со штампом 22:00 UTC дня T = торговый день T+1, закрытие ~21:00 UTC дня T+1 -> известно к 00:00 UTC T+2,
    # то есть признак дня d (закрытие d = 00:00 d+1) берёт бар с T+1 <= d
    avail = (n.index + pd.Timedelta(hours=2)).normalize()    # 22:00 T -> T+1
    c = pd.Series(n["close"].to_numpy(float), index=avail)
    c = c[~c.index.duplicated(keep="last")]
    dd20 = c / c.rolling(20, min_periods=15).max() - 1
    r1 = c.pct_change()
    flag = ((dd20 <= TH_NAS_DD20) | (r1 <= TH_NAS_DAY)).astype(float)
    return flag


def votes(shift_days=0):
    D = K.load_daily(["d_univ", "d_tradable", "d_btc_struct", "d_br_ema50", "d_fund_3d", "d_ls_acc", "d_ret_1d"])
    days = pd.Index(sorted(D["date"].unique()))
    U = D[D.u_main == 1]
    B = D[D.sym == "BTCUSDT"].set_index("date")
    V = pd.DataFrame(index=days)
    V["V1"] = B["d_btc_struct"].reindex(days)
    s4 = btc_struct_4h()
    V["V2"] = s4.reindex(days)
    br = D.groupby("date")["d_br_ema50"].first().reindex(days)     # ширина панели (TradFi исключены с 03.12)
    V["V3"] = np.where(br >= TH_BR_UP, 1, np.where(br <= TH_BR_DN, -1, 0))
    V.loc[br.isna().to_numpy(), "V3"] = 0
    mf = U.groupby("date")["d_fund_3d"].median().reindex(days)
    pf = _rank_pct(mf, 90, 60)
    V["V4"] = np.where(pf >= TH_FUND_HI, -1, np.where(pf <= TH_FUND_LO, 1, 0))
    ml = U.groupby("date")["d_ls_acc"].median().reindex(days)
    pl = _rank_pct(ml, 90, 60)
    V["V5"] = np.where(pl >= TH_LS_HI, -1, np.where(pl <= TH_LS_LO, 1, 0))     # NaN (до 12.2021) -> 0
    nf = nas_flags()
    V["V6"] = nf.reindex(days, method="ffill", limit=4).fillna(0).to_numpy()
    rv = B["d_ret_1d"].reindex(days).rolling(7, min_periods=6).std()
    V["V7"] = (_rank_pct(rv, 365, 180) >= TH_RV_PCTL).astype(float).to_numpy()
    V[["V1", "V2"]] = V[["V1", "V2"]].fillna(0)
    if shift_days:
        V = V.shift(shift_days).fillna(0)
    V["S"] = V[["V1", "V2", "V3", "V4", "V5"]].sum(axis=1)
    V["side"] = np.where(V.S >= DIR_TH, 1, np.where(V.S <= -DIR_TH, -1, 0))
    kL = V.V6 + V.V7
    kS = V.V7
    k = np.where(V.side == 1, kL, kS)
    V["budget"] = np.where(V.side == 0, 0.0, np.where(k == 0, 1.0, np.where(k == 1, 0.5, 0.0)))
    # простое правило «только BTC D+4H»
    V["side_simple"] = np.where((V.V1 == V.V2) & (V.V1 != 0), V.V1, 0)
    return V


def describe_votes(V):
    out = {"days": int(len(V)), "from": str(V.index.min().date()), "to": str(V.index.max().date())}
    for c in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        out[c] = {str(k): int(v) for k, v in V[c].value_counts().sort_index().items()}
    out["side"] = {str(k): int(v) for k, v in V.side.value_counts().sort_index().items()}
    out["budget"] = {str(k): int(v) for k, v in V.budget.value_counts().sort_index().items()}
    out["side_simple"] = {str(k): int(v) for k, v in V.side_simple.value_counts().sort_index().items()}
    out["time_in_market"] = float((V.budget > 0).mean())
    return out


# ------------------------------------------------------------------------------------------- исходы (после заморозки)
def _base(V):
    D = K.load_daily(["d_univ", "d_tradable", "dy_ret_1d", "d_fund_1d",
                      "dy_tb_L_s10_t30_h5d", "dy_tb_S_s10_t30_h5d"])
    D = D.sort_values(["sym", "date"])
    D["fund_next"] = D.groupby("sym")["d_fund_1d"].shift(-1)       # funding дня входа (d+1), факт
    U = D[D.u_main == 1].copy()
    basket = U.groupby("date").agg(ret=("dy_ret_1d", "mean"), fund=("fund_next", "mean"))
    return U, basket.reindex(V.index)


LAG_MAIN = 5 + 5          # t_main (§0.5): Ньюи–Уэст по дневным средним, лаг = срок исхода 5 дн. + 5


def day_tmain(x):
    """Главная статистика записи для базы B: среднее по дням и t_main (NW, лаг 10). Недельная t — вторым рядом."""
    x = pd.Series(x).dropna()
    n = len(x)
    return float(x.mean()) if n else float("nan"), n, (K.nw_t(x.to_numpy(), LAG_MAIN) if n > 2 else float("nan"))


def week_block_se(x, lag=2):
    """Решение Fable 03.12 (ветка аудита): величина — среднее по дням в рынке; ошибка — блоки-недели из сумм
    отклонений дней недели от общего среднего, Ньюи–Уэст по неделям (лаг 2). Возвращает (se, se без NW)."""
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    e = x - x.mean()
    S = e.groupby(K.week_key(x.index)).sum().sort_index().to_numpy()
    v0 = (S @ S)
    v = v0
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (S[k:] @ S[:-k])
    return math.sqrt(max(v, 0)) / n, math.sqrt(v0) / n


def t_counted(x):
    """t в зачёт: меньшая по модулю из t_main (дни, NW 10) и недельных блоков с NW 2."""
    x = pd.Series(x).dropna()
    m, n, tm = day_tmain(x)
    se2, se0 = week_block_se(x)
    tb2 = m / se2 if se2 and se2 > 0 else float("nan")
    tb0 = m / se0 if se0 and se0 > 0 else float("nan")
    cands = [t for t in (tm, tb2) if t == t]
    tc = min(cands, key=abs) if cands else float("nan")
    return dict(mean=m, n_days=n, t_main=tm, t_week_blocks=tb0, t_week_blocks_nw2=tb2, t_counted=tc)


def nw_se(x):
    x = pd.Series(x).dropna().to_numpy()
    t = K.nw_t(x, LAG_MAIN)
    return abs(x.mean() / t) if t and t == t and t != 0 else float("nan")


def eval_all(V, U, basket, tag):
    res = {"tag": tag}
    pos = (V.side * V.budget).astype(float)
    pnl = pos * basket.ret.fillna(0) - pos * basket.fund.fillna(0) - K.COST_SIDE * pos.diff().abs().fillna(pos.abs())
    gross = pos * basket.ret.fillna(0)
    inm = V.budget > 0
    wk = K.week_key(V.index)
    per = K.period_of(V.index)
    # H-REG-1: дневной доход базы A на днях в рынке, t по неделям
    for nm, m in (("all", np.ones(len(V), bool)), ("P1", per == "P1"), ("P2", per == "P2")):
        mm = m & inm.to_numpy()
        mean, n, sd, t = K.block_t(pnl[mm], wk[mm], lag=2, conservative=True)
        res[f"A_{nm}"] = dict(mean_day_pct=100 * float(pnl[mm].mean()), week_mean_pct=100 * mean, n_weeks=n,
                              t_week=t, mde_week_pct=100 * K.mde(sd, n) if n > 2 else None,
                              sharpe=K.sharpe_daily(pnl[m]), gross_mean_day_pct=100 * float(gross[mm].mean()),
                              maxdd_pct=100 * K.max_dd(pnl[m]))
    res["A_time_in_market"] = float(inm.mean())
    res["A_monthly"] = K.monthly_summary(K.monthly(pnl[inm | ~inm]))
    res["A_always_long_basket_sharpe"] = K.sharpe_daily(basket.ret.fillna(0) - basket.fund.fillna(0))
    res["A_always_long_basket_maxdd_pct"] = 100 * K.max_dd(basket.ret.fillna(0) - basket.fund.fillna(0))
    # база B: R по строкам, «за» = сторона модели, «против» = обратная
    U = U.join(V[["side", "budget", "side_simple"]], on="date")
    U["R_with"] = np.where(U.side == 1, U.dy_tb_L_s10_t30_h5d, U.dy_tb_S_s10_t30_h5d)
    U["R_against"] = np.where(U.side == 1, U.dy_tb_S_s10_t30_h5d, U.dy_tb_L_s10_t30_h5d)
    U["wk"] = K.week_key(U.date)
    U["per"] = K.period_of(U.date)
    dirn = U[U.side != 0]
    dday = dirn.groupby("date").agg(w=("R_with", "mean"), a=("R_against", "mean"))
    dday["diff"] = dday.w - dday.a
    dday["wk"] = K.week_key(dday.index)
    dday["per"] = K.period_of(dday.index)
    for nm in ("all", "P1", "P2"):
        g = dday if nm == "all" else dday[dday.per == nm]
        mean, n, sd, t = K.block_t(g["diff"], g["wk"], lag=2, conservative=True)
        dm, dn, dt = day_tmain(g["diff"])
        res[f"B_diff_{nm}"] = dict(counted=t_counted(g["diff"]), diff_R_day=dm, n_days=dn, t_main=dt,
                                   diff_R_week=mean, n_weeks=n, t_week=t, mde_R_week=K.mde(sd, n) if n > 2 else None,
                                   with_R=float(g.w.mean()), against_R=float(g.a.mean()))
    # без топ-3 монет по вкладу в «за»
    contrib = dirn.groupby("sym")["R_with"].sum().sort_values(ascending=False)
    top3 = contrib.head(3).index.tolist()
    d2 = dirn[~dirn.sym.isin(top3)].groupby("date").agg(w=("R_with", "mean"), a=("R_against", "mean"))
    res["B_diff_wo_top3"] = dict(top3=top3, diff_R=float((d2.w - d2.a).mean()))
    # H-REG-3: вне рынка против бюджета 1
    U["R_both"] = (U.dy_tb_L_s10_t30_h5d + U.dy_tb_S_s10_t30_h5d) / 2
    out_days = U[U.side == 0].groupby("date")["R_both"].mean()
    b1_days = U[(U.side != 0) & (U.budget == 1)].groupby("date")["R_with"].mean()
    mo, no, so, _ = K.block_t(out_days, K.week_key(out_days.index))
    m1, n1, s1, _ = K.block_t(b1_days, K.week_key(b1_days.index))
    se = np.sqrt(so ** 2 / no + s1 ** 2 / n1) if no > 2 and n1 > 2 else np.nan
    se_d = math.sqrt(nw_se(out_days) ** 2 + nw_se(b1_days) ** 2)
    se_b = math.sqrt(week_block_se(out_days)[0] ** 2 + week_block_se(b1_days)[0] ** 2)
    res["H3"] = dict(out_R_day=float(out_days.mean()), budget1_R_day=float(b1_days.mean()),
                     diff_R_day=float(b1_days.mean() - out_days.mean()),
                     t_main=float((b1_days.mean() - out_days.mean()) / se_d) if se_d > 0 else None,
                     t_week_blocks_nw2=float((b1_days.mean() - out_days.mean()) / se_b) if se_b > 0 else None,
                     n_days_out=int(out_days.notna().sum()), n_days_b1=int(b1_days.notna().sum()),
                     out_R_week=mo, budget1_R_week=m1, diff_R_week=m1 - mo,
                     t_week=(m1 - mo) / se if se and se > 0 else None, n_weeks_out=no, n_weeks_b1=n1)
    b05 = U[(U.side != 0) & (U.budget == 0.5)].groupby("date")["R_with"].mean()
    b0 = U[(U.side != 0) & (U.budget == 0)].groupby("date")["R_with"].mean()
    res["buckets_R_with"] = {"1": float(b1_days.mean()), "0.5": float(b05.mean()) if len(b05) else None,
                             "0_dir": float(b0.mean()) if len(b0) else None, "out": float(out_days.mean())}
    return res, U, dday


def simple_spread(U):
    s = U[U.side_simple != 0].copy()
    s["w"] = np.where(s.side_simple == 1, s.dy_tb_L_s10_t30_h5d, s.dy_tb_S_s10_t30_h5d)
    s["a"] = np.where(s.side_simple == 1, s.dy_tb_S_s10_t30_h5d, s.dy_tb_L_s10_t30_h5d)
    d = s.groupby("date").agg(w=("w", "mean"), a=("a", "mean"))
    d["diff"] = d.w - d.a
    d["wk"] = K.week_key(d.index)
    d["per"] = K.period_of(d.index)
    return d


def boot_h4(dm, ds, n=5000, seed=1):
    """H-REG-4: парный бутстрэп по неделям разницы «модель − простое правило» в разрыве за/против."""
    rng = np.random.default_rng(seed)
    wm = dm.groupby("wk")["diff"].agg(["sum", "count"])
    ws = ds.groupby("wk")["diff"].agg(["sum", "count"])
    W = wm.index.union(ws.index)
    wm, ws = wm.reindex(W).fillna(0), ws.reindex(W).fillna(0)
    obs = wm["sum"].sum() / wm["count"].sum() - ws["sum"].sum() / ws["count"].sum()
    idx = rng.integers(0, len(W), size=(n, len(W)))
    a = wm["sum"].to_numpy()[idx].sum(1) / np.maximum(wm["count"].to_numpy()[idx].sum(1), 1)
    b = ws["sum"].to_numpy()[idx].sum(1) / np.maximum(ws["count"].to_numpy()[idx].sum(1), 1)
    d = a - b
    return dict(obs_diff_R=float(obs), p_le0=float((d <= 0).mean()), ci90=[float(np.percentile(d, 5)),
                                                                          float(np.percentile(d, 95))])


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    V = votes()
    U, basket = _base(V)
    res, UU, dday = eval_all(V, U, basket, "model")
    res["votes"] = describe_votes(V)
    ds = simple_spread(UU)
    for nm in ("all", "P1", "P2"):
        g = ds if nm == "all" else ds[ds.per == nm]
        mean, n, sd, t = K.block_t(g["diff"], g["wk"], lag=2, conservative=True)
        dm, dn, dt = day_tmain(g["diff"])
        res[f"simple_BTC_D4H_{nm}"] = dict(counted=t_counted(g["diff"]), diff_R_day=dm, n_days=dn, t_main=dt, diff_R_week=mean, n_weeks=n,
                                           t_week=t, with_R=float(g.w.mean()), against_R=float(g.a.mean()))
    res["H4"] = boot_h4(dday, ds)
    Vs = votes(shift_days=90)
    res_neg, UUs, _ = eval_all(Vs, U, basket, "neg_control_shift90")
    res["neg_control"] = {k: res_neg[k] for k in ("A_all", "B_diff_all", "B_diff_P1", "B_diff_P2")}
    dss = simple_spread(UUs)
    for nm in ("all", "P1", "P2"):
        g = dss if nm == "all" else dss[dss.per == nm]
        dm, dn, dt = day_tmain(g["diff"])
        res["neg_control"][f"simple_BTC_D4H_{nm}"] = dict(diff_R_day=dm, n_days=dn, t_main=dt, counted=t_counted(g["diff"]))
    # база A: недельная СУММА дохода (дни вне рынка = 0) — прежняя «средняя дневных по неделе» вводила в заблуждение
    pos = (V.side * V.budget).astype(float)
    pnl = pos * basket.ret.fillna(0) - pos * basket.fund.fillna(0) - K.COST_SIDE * pos.diff().abs().fillna(pos.abs())
    al = basket.ret.fillna(0) - basket.fund.fillna(0)
    wkA, perA = K.week_key(V.index), K.period_of(V.index)
    for nm in ("all", "P1", "P2"):
        m = np.ones(len(V), bool) if nm == "all" else (perA == nm)
        ws = pd.Series(pnl[m].to_numpy()).groupby(wkA[m]).sum()
        res[f"A_{nm}"]["week_sum_pct"] = 100 * float(ws.mean())
        res[f"A_{nm}"]["t_week_sum_nw2"] = K.nw_t(ws.to_numpy(), 2)
    def cdd(r):
        eq = np.cumprod(1 + np.asarray(r, float))
        return float((eq / np.maximum.accumulate(eq) - 1).min())
    res["A_compounded"] = dict(model_total_pct=100 * float(np.prod(1 + pnl) - 1), model_maxdd_pct=100 * cdd(pnl),
                               always_long_total_pct=100 * float(np.prod(1 + al) - 1),
                               always_long_maxdd_pct=100 * cdd(al))
    res["A_always_long_monthly"] = K.monthly_summary(K.monthly(al))
    res["A_not_worse_than_always_long"] = bool(res["A_compounded"]["model_maxdd_pct"] >= res["A_compounded"]["always_long_maxdd_pct"]
                                               and res["A_monthly"]["worst_month_pct"] >= res["A_always_long_monthly"]["worst_month_pct"])
    V.to_csv(os.path.join(OUT, "reg_votes.csv"))
    with open(os.path.join(OUT, "reg_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "votes":
        print(json.dumps(describe_votes(votes()), ensure_ascii=False, indent=1))
    elif sys.argv[1] == "run":
        run()
