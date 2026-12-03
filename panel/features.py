"""Панель «монета × час»: признаки по одной монете (проход 1) и по рынку (проход 2).

Строка (sym, ts): ts — открытие часа (мс UTC). Признаки f_* = состояние на закрытии этого часа (ts + 1h),
только по барам, закрытым к этому моменту. Старшие ТФ (4h, D) берутся по ПОСЛЕДНЕМУ ЗАКРЫТОМУ бару.
Описание каждого признака — в FEATURES.md (генерируется из DOC ниже).
"""
import os
import numpy as np, pandas as pd
from . import config as C, nb, rng, candles as CA

H = 3_600_000
D = 24 * H

DOC = {}   # имя -> описание (для FEATURES.md)


def doc(name, text):
    DOC[name] = text


def _rd(path):
    return pd.read_parquet(path) if os.path.exists(path) else None


def atr(h, l, c, n):
    pc = np.roll(c, 1)
    pc[0] = np.nan
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    tr[np.isnan(h)] = np.nan
    return pd.Series(tr).ewm(alpha=1 / n, min_periods=n, ignore_na=True).mean().to_numpy()


def atr_pct(h, l, c, n):
    """ATR в долях цены: Wilder-среднее TR_t / close_{t-1}. Масштабно-независимо: после обвала или памп-дампа
    не «тянет» старый абсолютный размах (у абсолютного ATR / close у LUNA 12.05.2022 выходило 1344, у AKE >1)."""
    pc = np.roll(c, 1)
    pc[0] = np.nan
    pc = np.where(np.isfinite(pc), pc, c)    # первый бар: нормировка на свой close
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0) / pc
    tr[np.isnan(h)] = np.nan
    return pd.Series(tr).ewm(alpha=1 / n, min_periods=n, ignore_na=True).mean().to_numpy()


def resample(g, P):
    """1h-сетка -> бары периода P (мс), выровнены по UTC. Возвращает DataFrame с индексом = открытие бара."""
    b = g["ts"] // P * P
    agg = g.assign(b=b).groupby("b").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"),
                                          qv=("qv", "sum"), v=("v", "sum"), nbar=("c", "count"))
    full = np.arange(agg.index.min(), agg.index.max() + P, P)
    return agg.reindex(full)


def map_closed(ts, P, idx, vals):
    """Для 1h-строки ts: значение последнего ЗАКРЫТОГО бара периода P к моменту ts + 1h."""
    want = (ts + H) // P * P - P
    pos = np.searchsorted(idx, want)
    ok = (pos < len(idx)) & (idx[np.minimum(pos, len(idx) - 1)] == want)
    out = np.full(len(ts), np.nan)
    out[ok] = np.asarray(vals, dtype=float)[pos[ok]]
    return out


def rolling_pctl(x, win, minp):
    """Процентиль текущего значения среди последних win значений (включая текущее). Причинно."""
    return pd.Series(x).rolling(win, min_periods=minp).rank(pct=True).to_numpy()


def cut_frozen(k):
    """Архив Binance после делистинга продолжает «замороженные» свечи без оборота (у FTT — 4 года, у 165 монет).
    Хвост после последнего часа с оборотом отрезается: монета считается снятой (delisted), если этот час раньше
    закрытого периода − 48 ч; исходы сделок, переживших делистинг, выходят по последнему настоящему close."""
    if k is None or not len(k) or "qv" not in k:
        return k
    q = pd.to_numeric(k["qv"], errors="coerce").fillna(0).to_numpy()
    if not (q > 0).any():
        return k.iloc[:0]
    return k[k["ts"] <= k["ts"].to_numpy()[q > 0].max()]


def symbol_panel(sym, parq=C.PARQ):
    k = cut_frozen(_rd(os.path.join(parq, "klines", f"{sym}.parquet")))
    if k is None or len(k) < 24 * 30:
        return None
    k = k.sort_values("ts").drop_duplicates("ts")
    grid = np.arange(k.ts.iloc[0], k.ts.iloc[-1] + H, H, dtype=np.int64)
    g = k.set_index("ts").reindex(grid)
    g.index.name = "ts"
    g = g.reset_index()
    ts = g["ts"].to_numpy(np.int64)
    o, h, l, c = (g[x].to_numpy(float) for x in "ohlc")
    qv, tbq = g["qv"].to_numpy(float), g["tbq"].to_numpy(float)
    n = len(g)
    F = {}

    # --- базовое
    doc("f_gap", "1 = часа нет в архиве (пропуск); признаки по окнам считаются по имеющимся барам")
    F["f_gap"] = np.isnan(c).astype(np.int8)
    doc("f_tradable", "1 = в этом часе был оборот (qv > 0); у делистнутых в конце бывают «замороженные» бары с нулём")
    F["f_tradable"] = (np.nan_to_num(qv) > 0).astype(np.int8)
    first_trade = ts[np.argmax(np.nan_to_num(qv) > 0)]
    doc("f_age_d", "дней с первого часа с оборотом")
    F["f_age_d"] = ((ts - first_trade) / D).astype(np.float32)
    F["close"] = c
    F["qv"] = qv

    cs = pd.Series(c).ffill().to_numpy()
    lc = np.log(cs)
    for hh in (1, 4, 24, 72, 168, 720):
        doc(f"f_ret_{hh}h", f"лог-доходность close за {hh} ч")
        F[f"f_ret_{hh}h"] = lc - np.roll(lc, hh)
        F[f"f_ret_{hh}h"][:hh] = np.nan

    # --- старшие ТФ
    h4 = resample(g, 4 * H)
    dd = resample(g, D)
    p1 = atr_pct(h, l, c, 14)
    p4 = atr_pct(*(h4[x].to_numpy(float) for x in "hlc"), 14)
    pD = atr_pct(*(dd[x].to_numpy(float) for x in "hlc"), 14)
    a1 = p1 * cs                       # в цене — только как нормировка расстояний
    i4, iD = h4.index.to_numpy(np.int64), dd.index.to_numpy(np.int64)
    doc("f_atr1h_pct", "ATR(14) 1h в долях цены (Wilder-среднее TR / предыдущий close)")
    F["f_atr1h_pct"] = p1
    doc("f_atr4h_pct", "ATR(14) по закрытым 4h в долях цены; единица стопа в исходах y_tb_*")
    F["f_atr4h_pct"] = map_closed(ts, 4 * H, i4, p4)
    doc("f_atrD_pct", "ATR(14) по закрытым D в долях цены")
    F["f_atrD_pct"] = map_closed(ts, D, iD, pD)
    doc("f_atr4h_pctl_1y", "процентиль f_atr4h_pct монеты за последний год (по часам, мин. 30 дней)")
    F["f_atr4h_pctl_1y"] = rolling_pctl(F["f_atr4h_pct"], 8760, 720)
    r1 = np.diff(lc, prepend=np.nan)
    sd24 = pd.Series(r1).rolling(24, min_periods=20).std().to_numpy()
    sd720 = pd.Series(r1).rolling(720, min_periods=500).std().to_numpy()
    doc("f_rv_ratio", "волатильность 1h-доходностей за 24 ч / за 30 дней (сжатие < 1, расширение > 1)")
    F["f_rv_ratio"] = sd24 / sd720
    c4 = h4["c"].to_numpy(float)
    m20 = pd.Series(c4).rolling(20, min_periods=20).mean()
    bbw = (4 * pd.Series(c4).rolling(20, min_periods=20).std() / m20).to_numpy()
    doc("f_bbw4h_pctl", "процентиль ширины Боллинджера(20, 2σ) на 4h за 180 баров 4h (низко = сжатие)")
    F["f_bbw4h_pctl"] = map_closed(ts, 4 * H, i4, rolling_pctl(bbw, 180, 60))

    # --- место в диапазоне, экстремумы, свипы
    hs_, ls_ = pd.Series(h), pd.Series(l)
    for N in (20, 60, 250):
        hi, lo = hs_.rolling(N, min_periods=N // 2).max().to_numpy(), ls_.rolling(N, min_periods=N // 2).min().to_numpy()
        doc(f"f_pos{N}_1h", f"место close в диапазоне последних {N} баров 1h (0 низ, 1 верх)")
        F[f"f_pos{N}_1h"] = (cs - lo) / (hi - lo)
    for N in (20, 60):
        hd, ld = dd["h"].rolling(N, min_periods=N // 2).max(), dd["l"].rolling(N, min_periods=N // 2).min()
        doc(f"f_pos{N}_D", f"место close в диапазоне последних {N} закрытых D (0 низ, 1 верх)")
        F[f"f_pos{N}_D"] = (cs - map_closed(ts, D, iD, ld)) / (map_closed(ts, D, iD, hd) - map_closed(ts, D, iD, ld))
    a4abs = F["f_atr4h_pct"] * cs
    for N in (24, 72, 168, 720):
        prev_hi = hs_.shift(1).rolling(N, min_periods=N // 2).max().to_numpy()
        prev_lo = ls_.shift(1).rolling(N, min_periods=N // 2).min().to_numpy()
        doc(f"f_dhh_{N}h", f"(макс. high предыдущих {N} ч − close) / ATR4h; ≤0 = обновили хай")
        F[f"f_dhh_{N}h"] = (prev_hi - cs) / a4abs
        doc(f"f_dll_{N}h", f"(close − мин. low предыдущих {N} ч) / ATR4h; ≤0 = обновили лой")
        F[f"f_dll_{N}h"] = (cs - prev_lo) / a4abs
        if N in (24, 168, 720):
            doc(f"f_swh_{N}h", f"1 = свип хая {N} ч с возвратом: high бара выше прежнего максимума, close ниже него")
            F[f"f_swh_{N}h"] = ((h > prev_hi) & (c < prev_hi)).astype(np.int8)
            doc(f"f_swl_{N}h", f"1 = свип лоя {N} ч с возвратом: low бара ниже прежнего минимума, close выше него")
            F[f"f_swl_{N}h"] = ((l < prev_lo) & (c > prev_lo)).astype(np.int8)

    # --- ликвидность: неснятые свинги
    up1, dn1 = nb.unswept(h, l, c, 5, 24 * 30)
    doc("f_liq_up_1h", "до ближайшего неснятого свинг-хая 1h (пивот ±5, до 30 дней) сверху, в ATR4h")
    F["f_liq_up_1h"] = (up1 - cs) / a4abs
    doc("f_liq_dn_1h", "до ближайшего неснятого свинг-лоя 1h снизу, в ATR4h")
    F["f_liq_dn_1h"] = (cs - dn1) / a4abs
    h4h, h4l, h4c = (h4[x].to_numpy(float) for x in "hlc")
    up4, dn4 = nb.unswept(h4h, h4l, h4c, 2, 6 * 90)
    doc("f_liq_up_4h", "до ближайшего неснятого свинг-хая 4h (пивот ±2, до 90 дней) по закрытому 4h, в ATR4h")
    F["f_liq_up_4h"] = (map_closed(ts, 4 * H, i4, up4) - cs) / a4abs
    doc("f_liq_dn_4h", "до ближайшего неснятого свинг-лоя 4h снизу, в ATR4h")
    F["f_liq_dn_4h"] = (cs - map_closed(ts, 4 * H, i4, dn4)) / a4abs
    dh, dl, dc = (dd[x].to_numpy(float) for x in "hlc")
    upd, dnd = nb.unswept(dh, dl, dc, 2, 365)
    doc("f_liq_up_D", "до ближайшего неснятого свинг-хая D (пивот ±2, до года), в ATR4h")
    F["f_liq_up_D"] = (map_closed(ts, D, iD, upd) - cs) / a4abs
    doc("f_liq_dn_D", "до ближайшего неснятого свинг-лоя D, в ATR4h")
    F["f_liq_dn_D"] = (cs - map_closed(ts, D, iD, dnd)) / a4abs

    # --- тренд: одно определение BOS (mr-v0.2) + структура HH/HL (старое «BTC D+4H»)
    d1, ag1 = nb.bos(h, l, c, 3)
    doc("f_bos_1h", "направление последнего BOS на 1h (пивоты ±3): +1/−1, 0 = не было")
    F["f_bos_1h"], F["f_bos_1h_age"] = d1.astype(np.float32), ag1
    doc("f_bos_1h_age", "баров 1h с последнего BOS")
    d4, ag4 = nb.bos(h4h, h4l, h4c, 2)
    doc("f_bos_4h", "направление последнего BOS на 4h (пивоты ±2, как mr-v0.2)")
    F["f_bos_4h"] = map_closed(ts, 4 * H, i4, d4)
    doc("f_bos_4h_age", "баров 4h с последнего BOS (в mr-v0.2 > 30 = «неясен»)")
    F["f_bos_4h_age"] = map_closed(ts, 4 * H, i4, ag4)
    dD, agD = nb.bos(dh, dl, dc, 2)
    doc("f_bos_D", "направление последнего BOS на D (пивоты ±2)")
    F["f_bos_D"] = map_closed(ts, D, iD, dD)
    doc("f_bos_D_age", "баров D с последнего BOS (в mr-v0.2 > 20 = «неясен»)")
    F["f_bos_D_age"] = map_closed(ts, D, iD, agD)
    doc("f_struct_4h", "структура HH/HL на 4h (пивоты ±2): +1 вверх, −1 вниз, 0 диапазон (как paper/core.structure_labels)")
    F["f_struct_4h"] = map_closed(ts, 4 * H, i4, nb.structure(h4h, h4l, 2))
    doc("f_struct_D", "структура HH/HL на D (пивоты ±2)")
    F["f_struct_D"] = map_closed(ts, D, iD, nb.structure(dh, dl, 2))
    for N in (20, 50, 200):
        e = pd.Series(dc).ewm(span=N, min_periods=N, ignore_na=True).mean().to_numpy()
        doc(f"f_ema{N}D_dist", f"close / EMA{N} по закрытым D − 1")
        F[f"f_ema{N}D_dist"] = cs / map_closed(ts, D, iD, e) - 1
        if N == 20:
            doc("f_ema20D_slope5", "наклон EMA20 D за 5 дней (отношение − 1)")
            F["f_ema20D_slope5"] = map_closed(ts, D, iD, e / np.roll(e, 5) - 1)

    # --- объём и усилие
    qs = pd.Series(qv)
    med720 = qs.shift(1).rolling(720, min_periods=240).median().to_numpy()
    doc("f_relvol_1h", "оборот часа / медиана оборота за предыдущие 30 дней")
    F["f_relvol_1h"] = qv / med720
    doc("f_relvol_24h", "оборот 24 ч / (24 × медиана часа за 30 дней)")
    F["f_relvol_24h"] = qs.rolling(24, min_periods=20).sum().to_numpy() / (24 * med720)
    qd = dd["qv"].to_numpy(float)
    doc("f_relvol_D", "оборот последнего закрытого дня / медиана дневного оборота за 30 предыдущих дней")
    F["f_relvol_D"] = map_closed(ts, D, iD, qd / pd.Series(qd).shift(1).rolling(30, min_periods=10).median().to_numpy())
    doc("f_taker_buy_1h", "доля покупок по рынку в обороте часа")
    F["f_taker_buy_1h"] = tbq / qv
    doc("f_taker_buy_24h", "доля покупок по рынку за 24 ч")
    F["f_taker_buy_24h"] = pd.Series(tbq).rolling(24, min_periods=20).sum().to_numpy() / qs.rolling(24, min_periods=20).sum().to_numpy()
    body = np.abs(c - o) / a1
    doc("f_effort_result", "результат на единицу усилия: (|close−open| / ATR1h) / относит. объём часа (мало = усилие без результата)")
    F["f_effort_result"] = body / F["f_relvol_1h"]
    doc("f_climax", "+1/−1 = кульминация: оборот часа ≥ 4 медиан, знак = цвет свечи; 0 нет")
    F["f_climax"] = np.where(F["f_relvol_1h"] >= 4, np.sign(c - o), 0).astype(np.float32)
    vb = pd.Series(g["v"].to_numpy(float))
    for N in (24, 168):
        vw = qs.rolling(N, min_periods=N // 2).sum() / vb.rolling(N, min_periods=N // 2).sum()
        doc(f"f_vwap{N}_dist", f"(close − VWAP {N} ч) / ATR4h")
        F[f"f_vwap{N}_dist"] = (cs - vw.to_numpy()) / a4abs
    doc("f_poc168_dist", "(close − POC профиля оборота за 168 ч, 48 бинов) / ATR4h")
    F["f_poc168_dist"] = (cs - nb.poc(h, l, c, qv, 168, 48)) / a4abs
    doc("f_turnover_med30", "медиана дневного оборота за 30 закрытых дней, $")
    F["f_turnover_med30"] = map_closed(ts, D, iD, pd.Series(qd).rolling(30, min_periods=10).median().to_numpy())
    doc("f_univ", "1 = монета в фильтре проекта по истории Binance: медиана оборота 30 дн. ≥ $300M, возраст ≥ 90 дн., "
                  "не TradFi (капитализацию ≥ $500M архив не даёт — не учтена)")
    doc("f_tradfi", "1 = TradFi-перп (акции, ETF, металлы, нефть, газ; список config.TRADFI) — не крипта")
    F["f_tradfi"] = C.tradfi_mask(sym, ts)
    F["f_univ"] = ((F["f_turnover_med30"] >= C.UNIV_MIN_TURNOVER_MED30) & (F["f_age_d"] >= C.UNIV_MIN_AGE_D)
                   & (F["f_tradfi"] == 0)).astype(np.int8)

    # --- funding
    fu = _rd(os.path.join(parq, "funding", f"{sym}.parquet"))
    tclose = ts + H
    if fu is not None and len(fu):
        ft, fr = fu["ts"].to_numpy(np.int64), fu["rate"].to_numpy(float)
        fi = fu["interval_h"].to_numpy(float)
        p = np.searchsorted(ft, tclose, side="right") - 1          # последний расчёт не позже закрытия часа
        okp = p >= 0
        doc("f_fund_last", "последняя рассчитанная ставка funding (доля за период)")
        F["f_fund_last"] = np.where(okp, fr[np.maximum(p, 0)], np.nan)
        cum = np.concatenate([[0.0], np.cumsum(fr)])
        p3 = np.searchsorted(ft, tclose - 72 * H, side="right") - 1
        doc("f_fund_sum3d", "сумма ставок funding за 3 дня")
        F["f_fund_sum3d"] = np.where(okp, cum[p + 1] - cum[p3 + 1], np.nan)
        pct = pd.Series(fr, index=pd.to_datetime(ft, unit="ms")).rolling("365D", min_periods=30).rank(pct=True).to_numpy()
        doc("f_fund_pctl_1y", "процентиль последней ставки funding среди ставок монеты за год")
        F["f_fund_pctl_1y"] = np.where(okp, pct[np.maximum(p, 0)], np.nan)
        iv = np.where(np.isnan(fi), 8.0, fi)
        nxt = ft[np.maximum(p, 0)] + iv[np.maximum(p, 0)] * H
        doc("f_h_to_fund", "часов от закрытия часа до следующего расчёта funding (по последнему интервалу)")
        F["f_h_to_fund"] = np.where(okp, (nxt - tclose) / H, np.nan)
        # для исходов: сумма ставок, рассчитанных не позже НАЧАЛА бара (вход по open не платит расчёт в этот момент)
        pb = np.searchsorted(ft, ts, side="right")
        fcum = cum[pb]
        fflag = 0
    else:
        for x in ("f_fund_last", "f_fund_sum3d", "f_fund_pctl_1y", "f_h_to_fund"):
            F[x] = np.full(n, np.nan)
        fcum = np.floor((ts - ts[0]) / (8 * H)) * C.FUNDING_FALLBACK
        fflag = 1
    doc("y_fund_fallback", "1 = истории funding нет, в исходах взято 0.01%/8ч")
    F["y_fund_fallback"] = np.full(n, fflag, np.int8)

    # --- премия перпа
    pr = _rd(os.path.join(parq, "premium", f"{sym}.parquet"))
    if pr is not None and len(pr):
        pm = pd.Series(pr["prem"].to_numpy(float), index=pr["ts"].to_numpy(np.int64)).reindex(ts).to_numpy()
    else:
        pm = np.full(n, np.nan)
    doc("f_prem_1h", "премия перпа к индексу на закрытии часа")
    F["f_prem_1h"] = pm
    doc("f_prem_24h", "средняя премия за 24 ч")
    F["f_prem_24h"] = pd.Series(pm).rolling(24, min_periods=12).mean().to_numpy()

    # --- OI и L/S (архив: BTC с 09.2020, альты с 12.2021; раньше NaN)
    me = _rd(os.path.join(parq, "metrics", f"{sym}.parquet"))
    cols = ["oi", "oi_usd", "ls_top_acc", "ls_top_pos", "ls_acc", "taker_ls"]
    if me is not None and len(me):
        M = me.set_index("ts")[cols].reindex(ts)
    else:
        M = pd.DataFrame(np.nan, index=ts, columns=cols)
    loi = np.log(M["oi"].to_numpy(float))
    for hh in (1, 4, 24, 168):
        doc(f"f_oi_chg_{hh}h", f"лог-изменение OI (в контрактах) за {hh} ч")
        x = loi - np.roll(loi, hh)
        x[:hh] = np.nan
        F[f"f_oi_chg_{hh}h"] = x
    doc("f_oi_usd", "OI, $")
    F["f_oi_usd"] = M["oi_usd"].to_numpy(float)
    doc("f_oi_turnover", "OI / оборот за 24 ч")
    F["f_oi_turnover"] = F["f_oi_usd"] / qs.rolling(24, min_periods=20).sum().to_numpy()
    doc("f_ls_acc", "L/S по всем счетам (Binance «long/short account ratio»)")
    F["f_ls_acc"] = M["ls_acc"].to_numpy(float)
    doc("f_ls_top_pos", "L/S топ-трейдеров по позициям")
    F["f_ls_top_pos"] = M["ls_top_pos"].to_numpy(float)
    doc("f_ls_top_acc", "L/S топ-трейдеров по счетам")
    F["f_ls_top_acc"] = M["ls_top_acc"].to_numpy(float)
    doc("f_taker_ls", "taker buy/sell по объёму, среднее за час (5-мин метрики)")
    F["f_taker_ls"] = M["taker_ls"].to_numpy(float)
    lla = np.log(F["f_ls_acc"])
    doc("f_ls_acc_chg24", "лог-изменение L/S по счетам за 24 ч")
    F["f_ls_acc_chg24"] = lla - np.roll(lla, 24)
    F["f_ls_acc_chg24"][:24] = np.nan
    doc("f_top_vs_all", "log(L/S топ по позициям / L/S всех счетов): >0 топы длиннее толпы")
    F["f_top_vs_all"] = np.log(F["f_ls_top_pos"]) - lla
    doc("f_ls_acc_pctl_90d", "процентиль L/S по счетам монеты за 90 дней")
    F["f_ls_acc_pctl_90d"] = rolling_pctl(F["f_ls_acc"], 2160, 240)

    # --- время (момент решения = закрытие часа)
    tt = pd.to_datetime(tclose, unit="ms", utc=True)
    doc("f_hour", "час UTC момента решения (закрытие часа = вход)")
    F["f_hour"] = tt.hour.to_numpy(np.int8)
    doc("f_dow", "день недели момента решения (0 = пн)")
    F["f_dow"] = tt.dayofweek.to_numpy(np.int8)
    hr = F["f_hour"]
    doc("f_session", "сессия по часу решения UTC: 0 Азия 00–07, 1 Лондон 07–13, 2 Нью-Йорк 13–21, 3 поздняя 21–24")
    F["f_session"] = np.select([hr < 7, hr < 13, hr < 21], [0, 1, 2], 3).astype(np.int8)

    # --- свечи, фигуры Нисона, индикаторы Элдера: 1h, последний закрытый 4h и D
    for tf, src, P_, idx_ in (("1h", None, None, None), ("4h", h4, 4 * H, i4), ("D", dd, D, iD)):
        if src is None:
            cf = CA.candle_feats(o, h, l, c, g["v"].to_numpy(float))
        else:
            cf = CA.candle_feats(*(src[x].to_numpy(float) for x in ("o", "h", "l", "c", "v")))
        for k_, v_ in cf.items():
            name = f"f_c{tf}_{k_}"
            doc(name, f"{tf}: {CA.DOC[k_]}")
            arr = v_ if src is None else map_closed(ts, P_, idx_, v_)
            F[name] = arr.astype(np.float32)

    # --- диапазон по Данику (range-lexx-v1.1): маркер контекста, не сигнал входа
    for k_, v_ in rng.range_features(h, l, c, g["v"].to_numpy(float)).items():
        doc(k_, rng.DOC[k_])
        F[k_] = v_

    out = pd.DataFrame(F)
    out.insert(0, "ts", ts)
    out.insert(0, "sym", sym)
    for col in out.columns:
        if out[col].dtype == np.float64 and col not in ("close", "qv", "f_oi_usd", "f_turnover_med30"):
            out[col] = out[col].astype(np.float32)
    aux = dict(o=o, h=h, l=l, c=c, fcum=fcum, ts=ts, atr4=F["f_atr4h_pct"].astype(float))
    return out, aux
