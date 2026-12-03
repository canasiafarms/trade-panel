"""Дневная панель «монета × день» (ARCHITECTURE-v2.1, поправка 7: строится первой).

Строка (sym, day): day — дата UTC (мс начала дня). Признаки d_* = состояние на закрытии дня (00:00 UTC следующего
дня), только по закрытым барам. Вход для исходов — open следующего дня (первый час). Барьеры проверяются по
часовому пути (точнее, чем по дневным свечам), издержки и funding — как в часовой панели.

Исходы дневной панели:
  dy_ret_{n}d            close дня входа+n−1 к цене входа (лонг)
  dy_mfe_{n}d / dy_mae_{n}d
  dy_tb_{L|S}_s{k*10}_t{r*10}_h{n}d / dy_tbc_*   стоп k × ATR(14) D, цель r·стоп, срок n дней
Запуск: python -m panel.daily [--workers 4]
"""
import argparse, glob, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from . import config as C, nb, features as FE, rng, candles as CA

H, D = FE.H, FE.D
DKS = np.array([0.5, 1.0, 2.0])          # 0.5–2 ATR D ≈ 2–10% у альтов: покрывает стопы 3–8% Серёги
DRS = np.array([1.5, 3.0])
DHS_D = (5, 10, 30)                      # дней
DFWD = (1, 3, 5, 10, 30)
DMFE = (5, 10, 30)
DDOC = {}


def ddoc(k, v):
    DDOC[k] = v


def prereg150():
    p = "/mnt/project-files/paper/prereg_syms.txt"
    return set(open(p).read().split()) if os.path.exists(p) else set()


def dtb_names():
    return [f"{s}_s{int(k*10)}_t{int(r*10)}_h{h}d" for s in "LS" for k in DKS for r in DRS for h in DHS_D]


def symbol_daily(sym, parq=C.PARQ, closed_ms=None):
    k = FE.cut_frozen(FE._rd(os.path.join(parq, "klines", f"{sym}.parquet")))
    if k is None or len(k) < 24 * 30:
        return None
    k = k.sort_values("ts").drop_duplicates("ts")
    t0 = k.ts.iloc[0] // D * D
    grid = np.arange(t0, k.ts.iloc[-1] + H, H, dtype=np.int64)
    g = k.set_index("ts").reindex(grid)
    g.index.name = "ts"
    g = g.reset_index()
    ts1 = g["ts"].to_numpy(np.int64)
    o1, h1, l1, c1 = (g[x].to_numpy(float) for x in "ohlc")
    qv1 = g["qv"].to_numpy(float)
    # дневные бары
    b = ts1 // D * D
    gd = g.assign(b=b, tbq=g["tbq"]).groupby("b").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                                                     c=("c", "last"), qv=("qv", "sum"), tbq=("tbq", "sum"),
                                                     v=("v", "sum"), nh=("c", "count"))
    day = gd.index.to_numpy(np.int64)
    o, h, l, c = (gd[x].to_numpy(float) for x in "ohlc")
    qv, tbq = gd["qv"].to_numpy(float), gd["tbq"].to_numpy(float)
    n = len(gd)
    cs = pd.Series(c).ffill().to_numpy()
    lc = np.log(cs)
    F = {"sym": sym, "day": day, "close": c, "qv": qv}
    ddoc("d_hours", "сколько часовых баров в дне (24 = полный; меньше — пропуски или первый/последний день)")
    F["d_hours"] = gd["nh"].to_numpy(np.int8)
    first = day[np.argmax(np.nan_to_num(qv) > 0)]
    ddoc("d_age_d", "дней с первого дня с оборотом")
    F["d_age_d"] = (day - first) / D
    for m in (1, 3, 7, 14, 30, 60, 90, 180):
        ddoc(f"d_ret_{m}d", f"лог-доходность close за {m} дн.")
        x = lc - np.roll(lc, m)
        x[:m] = np.nan
        F[f"d_ret_{m}d"] = x
    ap_ = FE.atr_pct(h, l, c, 14)
    a = ap_ * cs                       # в цене — только как нормировка расстояний
    ddoc("d_atr_pct", "ATR(14) D в долях цены (Wilder-среднее TR / предыдущий close) — единица стопа в dy_tb_*")
    F["d_atr_pct"] = ap_
    ddoc("d_atr_pctl_1y", "процентиль d_atr_pct монеты за год")
    F["d_atr_pctl_1y"] = FE.rolling_pctl(F["d_atr_pct"], 365, 30)
    r1 = np.diff(lc, prepend=np.nan)
    for m in (20, 60):
        ddoc(f"d_vol_{m}d", f"ст. откл. дневных лог-доходностей за {m} дн. (годовая = ×√365)")
        F[f"d_vol_{m}d"] = pd.Series(r1).rolling(m, min_periods=int(m * 0.75)).std().to_numpy()
    hs_, ls_ = pd.Series(h), pd.Series(l)
    for m in (20, 55, 250):
        hi = hs_.rolling(m, min_periods=m // 2).max().to_numpy()
        lo = ls_.rolling(m, min_periods=m // 2).min().to_numpy()
        ddoc(f"d_pos{m}", f"место close в диапазоне {m} дней (0 низ, 1 верх)")
        F[f"d_pos{m}"] = (cs - lo) / (hi - lo)
        ph = hs_.shift(1).rolling(m, min_periods=m // 2).max().to_numpy()
        pl = ls_.shift(1).rolling(m, min_periods=m // 2).min().to_numpy()
        ddoc(f"d_brk_hi{m}", f"1 = close выше максимума предыдущих {m} дней (пробой, как у «черепах»)")
        F[f"d_brk_hi{m}"] = (c > ph).astype(np.int8)
        ddoc(f"d_brk_lo{m}", f"1 = close ниже минимума предыдущих {m} дней")
        F[f"d_brk_lo{m}"] = (c < pl).astype(np.int8)
        ddoc(f"d_swh{m}", f"1 = свип хая {m} дней с возвратом (high выше, close ниже прежнего максимума)")
        F[f"d_swh{m}"] = ((h > ph) & (c < ph)).astype(np.int8)
        ddoc(f"d_swl{m}", f"1 = свип лоя {m} дней с возвратом")
        F[f"d_swl{m}"] = ((l < pl) & (c > pl)).astype(np.int8)
        ddoc(f"d_dhh{m}", f"(макс. high предыдущих {m} дн. − close) / ATR D")
        F[f"d_dhh{m}"] = (ph - cs) / a
        ddoc(f"d_dll{m}", f"(close − мин. low предыдущих {m} дн.) / ATR D")
        F[f"d_dll{m}"] = (cs - pl) / a
    for m in (20, 50, 100, 200):
        e = pd.Series(c).ewm(span=m, min_periods=m, ignore_na=True).mean().to_numpy()
        ddoc(f"d_ema{m}_dist", f"close / EMA{m} D − 1")
        F[f"d_ema{m}_dist"] = cs / e - 1
    ddoc("d_struct", "структура HH/HL на D (пивоты ±2): +1/−1/0")
    F["d_struct"] = nb.structure(h, l, 2)
    dB, agB = nb.bos(h, l, c, 2)
    ddoc("d_bos", "последний BOS на D (пивоты ±2)")
    F["d_bos"] = dB.astype(np.float32)
    ddoc("d_bos_age", "дней с последнего BOS")
    F["d_bos_age"] = agB
    # недельная структура по закрытым неделям (понедельник UTC)
    wk = (day // D + 3) // 7          # эпоха 1970-01-01 — четверг; +3 -> неделя с понедельника
    W = pd.DataFrame({"wk": wk, "h": h, "l": l, "c": c}).groupby("wk").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    ws = nb.structure(W["h"].to_numpy(float), W["l"].to_numpy(float), 2)
    wmap = pd.Series(ws, index=W.index)
    ddoc("d_struct_W", "структура HH/HL по последней ЗАКРЫТОЙ неделе (пивоты ±2)")
    F["d_struct_W"] = wmap.reindex(wk - 1).to_numpy()
    up, dn = nb.unswept(h, l, c, 2, 365)
    ddoc("d_liq_up", "до ближайшего неснятого свинг-хая D сверху (до года), в ATR D")
    F["d_liq_up"] = (up - cs) / a
    ddoc("d_liq_dn", "до ближайшего неснятого свинг-лоя D снизу, в ATR D")
    F["d_liq_dn"] = (cs - dn) / a
    q = pd.Series(qv)
    ddoc("d_relvol", "оборот дня / медиана 30 предыдущих дней")
    F["d_relvol"] = qv / q.shift(1).rolling(30, min_periods=10).median().to_numpy()
    ddoc("d_taker_buy", "доля покупок по рынку за день")
    F["d_taker_buy"] = tbq / qv
    ddoc("d_taker_buy_7d", "доля покупок по рынку за 7 дней")
    F["d_taker_buy_7d"] = pd.Series(tbq).rolling(7, min_periods=5).sum().to_numpy() / q.rolling(7, min_periods=5).sum().to_numpy()
    ddoc("d_turnover_med30", "медиана дневного оборота за 30 дней, $")
    F["d_turnover_med30"] = q.rolling(30, min_periods=10).median().to_numpy()
    ddoc("d_univ", "1 = фильтр проекта по истории: медиана оборота 30 дн. ≥ $300M, возраст ≥ 90 дн., не TradFi (без капы)")
    ddoc("d_tradfi", "1 = TradFi-перп (не крипта; список config.TRADFI)")
    F["d_tradfi"] = C.tradfi_mask(sym, day)
    F["d_univ"] = ((F["d_turnover_med30"] >= C.UNIV_MIN_TURNOVER_MED30) & (F["d_age_d"] >= C.UNIV_MIN_AGE_D)
                   & (F["d_tradfi"] == 0)).astype(np.int8)
    ddoc("d_univ100", "то же с порогом оборота $100M (старый фильтр v2)")
    F["d_univ100"] = ((F["d_turnover_med30"] >= 100e6) & (F["d_age_d"] >= C.UNIV_MIN_AGE_D)
                      & (F["d_tradfi"] == 0)).astype(np.int8)
    ddoc("d_tradable", "1 = в этот день был оборот")
    F["d_tradable"] = (np.nan_to_num(qv) > 0).astype(np.int8)
    # funding
    fu = FE._rd(os.path.join(parq, "funding", f"{sym}.parquet"))
    dend = day + D
    if fu is not None and len(fu):
        ft, fr = fu["ts"].to_numpy(np.int64), fu["rate"].to_numpy(float)
        cum = np.concatenate([[0.0], np.cumsum(fr)])
        p = np.searchsorted(ft, dend, side="right")
        for m in (1, 3, 7, 30):
            pm = np.searchsorted(ft, dend - m * D, side="right")
            ddoc(f"d_fund_{m}d", f"сумма ставок funding за {m} дн.")
            F[f"d_fund_{m}d"] = np.where(p > 0, cum[p] - cum[pm], np.nan)
        pct = pd.Series(fr, index=pd.to_datetime(ft, unit="ms")).rolling("365D", min_periods=30).rank(pct=True).to_numpy()
        ddoc("d_fund_pctl_1y", "процентиль последней ставки funding монеты за год")
        F["d_fund_pctl_1y"] = np.where(p > 0, pct[np.maximum(p - 1, 0)], np.nan)
        fcum1 = cum[np.searchsorted(ft, ts1, side="right")]
        ffl = 0
    else:
        for m in (1, 3, 7, 30):
            F[f"d_fund_{m}d"] = np.full(n, np.nan)
        F["d_fund_pctl_1y"] = np.full(n, np.nan)
        fcum1 = np.floor((ts1 - ts1[0]) / (8 * H)) * C.FUNDING_FALLBACK
        ffl = 1
    F["dy_fund_fallback"] = np.full(n, ffl, np.int8)
    pr = FE._rd(os.path.join(parq, "premium", f"{sym}.parquet"))
    if pr is not None and len(pr):
        pd_ = pd.Series(pr["prem"].to_numpy(float), index=pr["ts"].to_numpy(np.int64) // D * D).groupby(level=0).mean()
        ddoc("d_prem", "средняя премия перпа за день")
        F["d_prem"] = pd_.reindex(day).to_numpy()
    else:
        F["d_prem"] = np.full(n, np.nan)
    me = FE._rd(os.path.join(parq, "metrics", f"{sym}.parquet"))
    if me is not None and len(me):
        md = me.assign(d=me.ts // D * D).groupby("d").last()
        M = md.reindex(day)
    else:
        M = pd.DataFrame(np.nan, index=day, columns=["oi", "oi_usd", "ls_acc", "ls_top_pos", "ls_top_acc", "taker_ls"])
    loi = np.log(M["oi"].to_numpy(float))
    for m in (1, 7, 30):
        ddoc(f"d_oi_chg_{m}d", f"лог-изменение OI (контракты, на конец дня) за {m} дн.")
        x = loi - np.roll(loi, m)
        x[:m] = np.nan
        F[f"d_oi_chg_{m}d"] = x
    ddoc("d_oi_usd", "OI на конец дня, $")
    F["d_oi_usd"] = M["oi_usd"].to_numpy(float)
    for col, nm in (("ls_acc", "d_ls_acc"), ("ls_top_pos", "d_ls_top_pos"), ("ls_top_acc", "d_ls_top_acc")):
        ddoc(nm, f"{col} на конец дня (Binance, 5-мин метрики)")
        F[nm] = M[col].to_numpy(float)
    ddoc("d_top_vs_all", "log(L/S топ по позициям / L/S всех счетов)")
    F["d_top_vs_all"] = np.log(F["d_ls_top_pos"]) - np.log(F["d_ls_acc"])
    dt = pd.to_datetime(dend, unit="ms", utc=True)
    ddoc("d_dow", "день недели дня ВХОДА (следующего дня), 0 = пн")
    F["d_dow"] = dt.dayofweek.to_numpy(np.int8)
    ddoc("d_month", "месяц дня входа")
    F["d_month"] = dt.month.to_numpy(np.int8)

    # ---- исходы по часовому пути: строка дня d -> часовая строка 23:00 дня d (вход open 00:00 d+1)
    cm = closed_ms if closed_ms is not None else int(pd.Timestamp(C.CLOSED_FROM, tz="UTC").value // 10**6)
    n_valid = len(ts1)
    delisted = int(ts1[-1]) < cm - 48 * H
    atr_h = np.full(len(ts1), np.nan)
    last_h = day + D - H
    pos = np.searchsorted(ts1, last_h)
    ok = (pos < len(ts1)) & (ts1[np.minimum(pos, len(ts1) - 1)] == last_h)
    atr_h[pos[ok]] = F["d_atr_pct"][ok]
    R, code = nb.tb_kernel(o1, h1, l1, c1, atr_h, fcum1, n_valid, delisted, DKS, DRS,
                           np.array([x * 24 for x in DHS_D], np.int64),
                           C.FEE_TAKER + C.SLIPPAGE, C.FEE_TAKER + C.SLIPPAGE, C.FEE_MAKER, C.FEE_TAKER + C.SLIPPAGE)
    Fw, MF, MA = nb.fwd_kernel(o1, h1, l1, c1, n_valid, delisted, np.array([x * 24 for x in DFWD], np.int64),
                               np.array([x * 24 for x in DMFE], np.int64))
    sel = np.full(n, -1)
    sel[ok] = pos[ok]
    good = sel >= 0
    def pick(arr):
        out = np.full((n,) + arr.shape[1:], np.nan, np.float32)
        out[good] = arr[sel[good]]
        return out
    Fw, MF, MA, Rd = pick(Fw), pick(MF), pick(MA), pick(R)
    cd = np.full((n, code.shape[1]), -9, np.int8)
    cd[good] = code[sel[good]]
    for q, m in enumerate(DFWD):
        F[f"dy_ret_{m}d"] = Fw[:, q]
    for q, m in enumerate(DMFE):
        F[f"dy_mfe_{m}d"] = MF[:, q]
        F[f"dy_mae_{m}d"] = MA[:, q]
    for j, nm in enumerate(dtb_names()):
        F[f"dy_tb_{nm}"] = Rd[:, j]
        F[f"dy_tbc_{nm}"] = cd[:, j]
    F["delisted"] = np.full(n, int(delisted), np.int8)
    # исходы только для торгуемых дней (аудит 03.12: на днях без оборота ATR ~1e-7 и |R| астрономический)
    nt = F["d_tradable"] == 0
    for k_ in list(F):
        if k_.startswith("dy_"):
            v_ = np.asarray(F[k_]).copy()
            if k_.startswith("dy_tbc_"):
                v_[nt] = -9
            else:
                v_ = v_.astype(float); v_[nt] = np.nan
            F[k_] = v_
    # --- свечи, фигуры Нисона, индикаторы Элдера на D
    for k_, v_ in CA.candle_feats(o, h, l, c, gd["v"].to_numpy(float)).items():
        ddoc(f"d_cD_{k_}", "D: " + CA.DOC[k_])
        F[f"d_cD_{k_}"] = v_.astype(np.float32)

    # --- диапазон по Данику (1h, range-lexx-v1.1): состояние на закрытии дня + события за день
    RF = rng.range_features(h1, l1, c1, g["v"].to_numpy(float))
    lasth = np.r_[np.where(np.diff(b))[0], len(b) - 1]
    for k_ in ("f_rng_status", "f_rng_n_active", "f_rng_pos", "f_rng_width", "f_rng_age_h", "f_rng_dist_bot_atr",
               "f_rng_dist_top_atr", "f_rng_touch_bot", "f_rng_touch_top", "f_rng_springs", "f_rng_upthrusts",
               "f_rng_spring_no_top", "f_rng_upthrust_no_bot"):
        dk = "d_" + k_[2:]
        ddoc(dk, rng.DOC[k_] + " — на закрытии дня")
        F[dk] = RF[k_][lasth]
    for k_, sgn, dk in (("f_rng_entry", 1, "d_rng_spring_ret_n"), ("f_rng_entry", -1, "d_rng_upthrust_ret_n"),
                        ("f_rng_break", 1, "d_rng_break_up_n"), ("f_rng_break", -1, "d_rng_break_dn_n")):
        ddoc(dk, f"Сколько раз за день {rng.DOC[k_].split(':')[0].lower()} = {sgn:+d}")
        F[dk] = pd.Series((RF[k_] == sgn).astype(np.float32)).groupby(b).sum().to_numpy(np.float32)
    out = pd.DataFrame(F)
    for col in out.columns:
        if out[col].dtype == np.float64 and col not in ("close", "qv", "d_oi_usd", "d_turnover_med30"):
            out[col] = out[col].astype(np.float32)
    return out


def _one(args):
    sym, parq = args
    try:
        return symbol_daily(sym, parq)
    except Exception:
        import traceback
        print("!", sym, traceback.format_exc()[-500:], flush=True)
        return None


def market(df):
    """Рынок по дням: BTC, сила против BTC, бета 90 дн., ширина, ранги."""
    btc = df[df.sym == "BTCUSDT"].set_index("day")
    B = pd.DataFrame({
        "d_btc_ret_1d": btc["d_ret_1d"], "d_btc_ret_7d": btc["d_ret_7d"], "d_btc_ret_30d": btc["d_ret_30d"],
        "d_btc_struct": btc["d_struct"], "d_btc_struct_W": btc["d_struct_W"], "d_btc_bos": btc["d_bos"],
        "d_btc_ema50_dist": btc["d_ema50_dist"], "d_btc_ema200_dist": btc["d_ema200_dist"],
        "d_btc_vol_20d": btc["d_vol_20d"]})
    df = df.join(B, on="day")
    df["d_rs_btc_7d"] = df["d_ret_7d"] - df["d_btc_ret_7d"]
    df["d_rs_btc_30d"] = df["d_ret_30d"] - df["d_btc_ret_30d"]
    bl = np.log(btc["close"].ffill())
    for m in (14, 90):
        b_m = (bl - bl.shift(m)).rename("b")
        df = df.join(b_m, on="day")
        df[f"d_rs_btc_{m}d"] = df[f"d_ret_{m}d" if m == 90 else "d_ret_14d"] - df["b"]
        df = df.drop(columns="b")
    parts = []
    for sym, g in df.groupby("sym", sort=False):
        g = g.sort_values("day")
        rc, rb = g["d_ret_1d"].astype(float), g["d_btc_ret_1d"].astype(float)
        beta = rc.rolling(90, min_periods=60).cov(rb) / rb.rolling(90, min_periods=60).var()
        parts.append(pd.DataFrame({"sym": sym, "day": g["day"].to_numpy(), "d_beta_btc_90d": beta.to_numpy(),
                                   "d_resid_30d": (g["d_ret_30d"] - beta * g["d_btc_ret_30d"]).to_numpy()}))
    df = df.merge(pd.concat(parts), on=["sym", "day"], how="left")
    act = (df.d_tradable == 1) & (df.d_age_d >= 30) & (df.d_tradfi == 0)
    uni = df.d_univ == 1
    up = (df.d_ret_7d > 0).astype(float).where(df.d_ret_7d.notna())
    ab = (df.d_ema50_dist > 0).astype(float).where(df.d_ema50_dist.notna())
    t = pd.DataFrame({"day": df.day, "up": up, "ab": ab})
    gu, ga = t[uni].groupby("day"), t[act].groupby("day")
    br = pd.DataFrame({"ua": ga["up"].mean(), "ea": ga["ab"].mean(), "na": ga.size()}).join(
        pd.DataFrame({"uu": gu["up"].mean(), "eu": gu["ab"].mean(), "nu": gu.size()}), how="left")
    use = br["nu"].fillna(0) >= 10
    br["d_br_up7"] = np.where(use, br["uu"], br["ua"])
    br["d_br_ema50"] = np.where(use, br["eu"], br["ea"])
    br["d_br_n"] = np.where(use, br["nu"], br["na"])
    df = df.join(br[["d_br_up7", "d_br_ema50", "d_br_n"]], on="day")
    for src, nm in (("d_ret_30d", "d_xs_rank_ret30"), ("d_rs_btc_30d", "d_xs_rank_rs30"),
                    ("d_fund_7d", "d_xs_rank_fund7"), ("d_atr_pct", "d_xs_rank_atr"), ("d_beta_btc_90d", "d_xs_rank_beta")):
        df.loc[act, nm] = df[act].groupby("day")[src].rank(pct=True)
    df["d_in_prereg150"] = df.sym.isin(prereg150()).astype(np.int8)
    for col in df.columns:
        if df[col].dtype == np.float64 and col not in ("close", "qv", "d_oi_usd", "d_turnover_med30"):
            df[col] = df[col].astype(np.float32)
    return df


MKT_DOC = {
    "d_btc_*": "то же для BTC: ret 1/7/30 дн., структура D и W, BOS D, расстояние до EMA50/200, волатильность 20 дн.",
    "d_rs_btc_7d/14d/30d/90d": "сила против BTC: доходность монеты − доходность BTC",
    "d_beta_btc_90d": "бета дневных доходностей к BTC за 90 дней",
    "d_resid_30d": "доходность за 30 дней минус бета × BTC",
    "d_br_up7 / d_br_ema50 / d_br_n": "ширина рынка: доля монет фильтра (если < 10 — всех торгуемых) с ростом за 7 дн. / выше EMA50; размер базы",
    "d_xs_rank_*": "процентильный ранг крипто-монеты (без TradFi) в этот день: доходность 30 дн., сила против BTC 30 дн., funding 7 дн., ATR, бета",
    "d_in_prereg150": "1 = монета из списка 150 монет paper/prereg_syms.txt (на нём делались проверки O1)",
}


def build(parq=C.PARQ, out=None, workers=4, symbols=None):
    out = out or os.path.join(C.PANEL, "daily.parquet")
    t0 = time.time()
    syms = symbols or sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(parq, "klines", "*.parquet")))
    with ProcessPoolExecutor(workers) as ex:
        frames = [f for f in ex.map(_one, [(s, parq) for s in syms], chunksize=4) if f is not None]
    df = pd.concat(frames, ignore_index=True)
    df = market(df)
    df = df.sort_values(["day", "sym"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_parquet(out, index=False, compression="zstd")
    print(f"дневная панель: монет {df.sym.nunique()}, строк {len(df):,}, колонок {df.shape[1]}, {time.time()-t0:.0f} c", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(out=a.out, workers=a.workers)
