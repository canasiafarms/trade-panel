"""T1 — тренд-портфель на дневках (запись до прогона, раздел T1).

    python -m own.t1 run      # только после заморозки v1.0

Вселенная: BTC + топ-20 по d_turnover_med30 среди монет списка prereg150 (у них есть 15m для стопов), возраст ≥ 90 дн.
Сигнал TS = среднее знаков доходности за 10/20/30/50 дней. Режим BTC: TS_BTC ≥ +0.5 ВВЕРХ, ≤ −0.5 ВНИЗ.
"""
import json, os, sys
import numpy as np, pandas as pd
from . import common as K

K15 = os.environ.get("PAPER_CACHE", "/home/user/paper_cache")
OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
WINS = (10, 20, 30, 50)
TOPN = 20
STOP_ATR, STOP_MIN, STOP_SKIP = 2.0, 0.03, 0.15
TRAIL_ATR = 3.0
MAX_HOLD = None              # v1.0 [F: B2]: выхода по времени в основной нет; 60 — вторичное
MAX_HOLD_SEC = 60
COOLDOWN = 5
PORT_RISK, PORT_MAX_SIDE = 0.0015, 10   # v1.0 [F: B2]: до 10 в сторону × 0.15% = 1.5%, без пересчёта
PORT_SEC = (0.005, 3)                    # вторичное: портфель v0.9
LEV = 5.0
D_MS = 86_400_000


class Path15:
    def __init__(self):
        self.c = {}

    def get(self, sym):
        if sym not in self.c:
            k = pd.read_pickle(f"{K15}/k15/{sym}.pkl")
            self.c[sym] = (k.index.to_numpy(np.int64), k["o"].to_numpy(float), k["h"].to_numpy(float),
                           k["l"].to_numpy(float), k["c"].to_numpy(float))
        return self.c[sym]

    def funding(self, sym):
        f = pd.read_pickle(f"{K15}/funding/{sym}.pkl")
        return f.index.to_numpy(np.int64), f.to_numpy(float)


def load():
    D = K.load_daily(["close", "d_in_prereg150", "d_turnover_med30", "d_age_d", "d_tradable", "d_atr_pct",
                      "d_rs_btc_30d"])
    D = D[D.d_in_prereg150 == 1]
    C = D.pivot(index="date", columns="sym", values="close").sort_index()
    TS = sum(np.sign(C / C.shift(w) - 1) for w in WINS) / len(WINS)
    TS = TS.where(sum((C / C.shift(w)).notna() for w in WINS) == len(WINS))
    elig = D[(D.d_age_d >= 90) & (D.d_tradable == 1)]
    top = elig.sort_values("d_turnover_med30", ascending=False).groupby("date").head(TOPN)
    INU = pd.DataFrame(False, index=C.index, columns=C.columns)
    for d, g in top.groupby("date"):
        INU.loc[d, g.sym.values] = True
    INU["BTCUSDT"] = C["BTCUSDT"].notna()
    RS = D.pivot(index="date", columns="sym", values="d_rs_btc_30d").reindex_like(C)
    RSU = RS.where(INU)
    weak5 = RSU.rank(axis=1, ascending=True, method="first") <= 5
    ATR = D.pivot(index="date", columns="sym", values="d_atr_pct").reindex_like(C)
    TURN = D.pivot(index="date", columns="sym", values="d_turnover_med30").reindex_like(C)
    btc = TS["BTCUSDT"]
    reg = pd.Series(np.where(btc >= 0.5, 1, np.where(btc <= -0.5, -1, 0)), index=C.index)
    return C, TS, INU, weak5, ATR, TURN, reg


def swing_d(cs, i, d, s0_px, e, atr_i, cap_mult=3.0):
    """ST1-S4 для T1: ближайший неснятый дневной свинг (пивоты ±3 по close, 60 дней до сигнала) за стопом S1,
    минус 0.2·ATR D; нет в пределах 3× — 3×."""
    dist = abs(e - s0_px)
    cap = e - d * cap_mult * dist
    lo = max(0, i - 60)
    x = cs[lo:i + 1]
    best = None
    for k in range(3, len(x) - 3):
        w = x[k - 3:k + 4]
        if np.isnan(w).any():
            continue
        if d == 1 and x[k] == w.min() and x[k] < s0_px and x[k] > cap and np.nanmin(x[k + 1:]) >= x[k]:
            best = x[k] if best is None else max(best, x[k])
        if d == -1 and x[k] == w.max() and x[k] > s0_px and x[k] < cap and np.nanmax(x[k + 1:]) <= x[k]:
            best = x[k] if best is None else min(best, x[k])
    if best is None:
        return cap
    return best - d * 0.2 * atr_i * e


def _trade_from(sym, i, d, C, TS, ATR, P, stop_mode="S1", max_hold=MAX_HOLD, ctx=None):
    """Одна сделка T1 по монете sym: сигнал на закрытии дня i, сторона d, вход open дня i+1. None — не исполнима."""
    t, o, h, l, c = P.get(sym)
    ft, fr = ctx["fund"](sym) if ctx else P.funding(sym)
    days = C.index
    n = len(days)
    cs = C[sym].to_numpy(float)
    ts_ = TS[sym].to_numpy(float)
    atr = ATR[sym].to_numpy(float)
    day_ms = (days.values.astype("datetime64[ms]").astype(np.int64))
    if np.isnan(atr[i]):
        return None
    stop_pct = max(STOP_MIN, STOP_ATR * atr[i])
    if stop_pct > STOP_SKIP:
        return dict(sym=sym, dir=d, sig_date=days[i], skipped=1, stop_pct=stop_pct)
    t0 = day_ms[i] + D_MS                       # open дня i+1
    j0 = np.searchsorted(t, t0)
    if j0 >= len(t) or t[j0] - t0 > 4 * 3600_000:
        return None
    entry = o[j0]
    stop = entry * (1 - d * stop_pct)
    if stop_mode in ("S2", "S3"):
        stop = entry * (1 - d * stop_pct * (2 if stop_mode == "S2" else 3))
    elif stop_mode == "S4":
        stop = swing_d(cs, i, d, stop, entry, atr[i])
    elif stop_mode == "S5":
        stop = entry * (1 - d * 0.08)
    elif stop_mode == "S6":
        stop = entry * (1 - d * (1 / LEV - 0.02))    # v1.0: поддерживающая маржа 2%
    risk_pct = abs(entry - stop) / entry
    best_close = entry
    reason, exit_px, exit_t = None, None, None
    k = i + 1
    while k < n:
        a, b = day_ms[k], day_ms[k] + D_MS
        ja, jb = np.searchsorted(t, a), np.searchsorted(t, b)
        if ja >= len(t):
            reason, exit_px, exit_t = "delisted", c[len(t) - 1], t[-1]
            break
        for j in range(max(ja, j0), jb):
            if d == 1 and l[j] <= stop:
                exit_px, exit_t, reason = min(o[j], stop) if j > j0 else stop, t[j], "stop"
                break
            if d == -1 and h[j] >= stop:
                exit_px, exit_t, reason = max(o[j], stop) if j > j0 else stop, t[j], "stop"
                break
        if reason:
            break
        if jb >= len(t):
            reason, exit_px, exit_t = "delisted", c[len(t) - 1], t[-1]
            break
        cl = cs[k] if not np.isnan(cs[k]) else c[jb - 1]
        best_close = max(best_close, cl) if d == 1 else min(best_close, cl)
        if not np.isnan(atr[k]) and stop_mode != "S6":
            tr = best_close - d * TRAIL_ATR * atr[k] * best_close
            stop = max(stop, tr) if d == 1 else min(stop, tr)
        sig_exit = (not np.isnan(ts_[k])) and ((d == 1 and ts_[k] <= 0) or (d == -1 and ts_[k] >= 0))
        if sig_exit or (max_hold is not None and k - i >= max_hold):
            if jb < len(t):
                exit_px, exit_t, reason = o[jb], t[jb], ("signal" if sig_exit else "time")
            else:
                exit_px, exit_t, reason = c[-1], t[-1], "delisted"
            break
        k += 1
    if reason is None:
        return {"open_end": 1}                  # открыта на конце открытого периода — не считаем
    fm = (ft > t0) & (ft <= exit_t)
    fund = float(fr[fm].sum()) * d              # доля номинала, лонг платит положительный
    gross = d * (exit_px / entry - 1)
    cost = 2 * K.COST_SIDE
    R_g = gross / risk_pct
    R = (gross - cost - fund) / risk_pct
    if stop_mode == "S6":                       # номинал 1%/8% депо; ликвидация = потеря маржи
        notional = 0.01 / 0.08
        pct = (-notional / LEV - notional * K.COST_SIDE) if reason == "stop" else notional * (gross - cost - fund)
    else:
        pct = 0.01 * R
    return dict(sym=sym, dir=d, sig_date=days[i], entry_t=int(t0), exit_t=int(exit_t), entry=entry,
                exit=exit_px, stop_pct=risk_pct, stop_pct_S1=stop_pct, R=R, R_gross=R_g,
                fund_R=-fund / risk_pct, pct=pct, reason=reason, hold_days=(exit_t - t0) / D_MS,
                skipped=0, stop_mode=stop_mode, liq=int(stop_mode == "S6" and reason == "stop"))


def simulate_coin(sym, C, TS, INU, weak5, ATR, reg, P, legs=("L", "S"), stop_mode="S1", max_hold=MAX_HOLD):
    """Сделки по одной монете (без портфельных ограничений). Решение по закрытию дня d, вход open d+1 (00:00 UTC).
    stop_mode (ST1): S1 исходный, S2/S3 — расстояние ×2/×3, S4 за дневным свингом, S5 аварийный 8%,
    S6 без стопа (ликвидация при 5× изолированной, номинал как у 8%). Входы одинаковы для всех вариантов.
    Монета, выпавшая из топ-20, ведётся до выхода по правилам (v1.0)."""
    days = C.index
    ts_ = TS[sym].to_numpy(float)
    inu = INU[sym].to_numpy(bool)
    wk = weak5[sym].to_numpy(bool)
    atr = ATR[sym].to_numpy(float)
    rg = reg.to_numpy()
    day_ms = (days.values.astype("datetime64[ms]").astype(np.int64))
    trades = []
    i, n = 0, len(days)
    last_exit = -10 ** 9
    while i < n - 1:
        if np.isnan(ts_[i]) or not inu[i] or i - last_exit < COOLDOWN or np.isnan(atr[i]):
            i += 1
            continue
        d = 0
        if "L" in legs and rg[i] == 1 and ts_[i] >= 0.5:
            d = 1
        elif "S" in legs and rg[i] == -1 and ts_[i] <= -0.5 and wk[i]:
            d = -1
        if d == 0:
            i += 1
            continue
        tr = _trade_from(sym, i, d, C, TS, ATR, P, stop_mode, max_hold)
        if tr is None:
            i += 1
            continue
        if tr.get("open_end"):
            break
        trades.append(tr)
        if tr.get("skipped"):
            i += 1
            continue
        last_exit = int(np.searchsorted(day_ms, tr["exit_t"], side="right") - 1)
        i = max(i + 1, last_exit)
    return trades


def portfolio(TR, C, risk=PORT_RISK, max_side=PORT_MAX_SIDE):
    """Портфель по правилам проекта: риск 0.5% на позицию, не больше 3 в сторону; при избытке — по обороту.
    Дневная переоценка по close. Возвращает принятые сделки и матрицы: зависящая от знака часть (цена + funding)
    без знака и издержки (от знака не зависят) — для перестановочного теста."""
    TR = TR[TR.skipped == 0].sort_values(["entry_t", "turn"], ascending=[True, False]).reset_index(drop=True)
    open_ = {1: [], -1: []}
    taken = []
    for r in TR.itertuples():
        for s_ in (1, -1):
            open_[s_] = [x for x in open_[s_] if x > r.entry_t]
        if len(open_[r.dir]) < max_side:
            open_[r.dir].append(r.exit_t)
            taken.append(r.Index)
    T = TR.loc[taken].reset_index(drop=True)
    idx = C.index
    pos = {d: i for i, d in enumerate(idx)}
    M = np.zeros((len(T), len(idx)))            # ход цены × вес, БЕЗ знака позиции, плюс funding без знака
    Cst = np.zeros(len(idx))
    for a, r in enumerate(T.itertuples()):
        w = risk / r.stop_pct
        e_day = pd.Timestamp(r.entry_t, unit="ms").normalize()
        x_day = pd.Timestamp(r.exit_t, unit="ms").normalize()
        rng = C[r.sym].loc[e_day:x_day]
        prev = r.entry
        for dday, px in rng.items():
            if dday == x_day:
                px = r.exit
            if np.isnan(px):
                continue
            M[a, pos[dday]] += w * (px - prev) / r.entry      # аудит F3: фиксированное количество, не номинал
            prev = px
        # funding: fund_R = -(сумма ставок × dir) / stop  ->  ставки без знака = -fund_R*stop*dir
        fund_raw = -r.fund_R * r.stop_pct * r.dir     # сумма ставок за удержание (лонг платит её)
        M[a, pos[x_day]] += -w * fund_raw              # для лонга (dir=+1) минус ставки; знак позиции ниже
        Cst[pos[e_day]] -= w * K.COST_SIDE
        Cst[pos[x_day]] -= w * K.COST_SIDE
    dirs = T["dir"].to_numpy(float)
    pnl = (M * dirs[:, None]).sum(0) + Cst
    return T, pnl, M, dirs, Cst


def held_by_day(T, C):
    """Матрица удержания: +1/−1 по дням, когда позиция открыта на закрытии дня (вход open дня e, выход в день x)."""
    H = pd.DataFrame(0, index=C.index, columns=C.columns, dtype=np.int8)
    for r in T.itertuples():
        e = pd.Timestamp(r.entry_t, unit="ms").normalize()
        x = pd.Timestamp(r.exit_t, unit="ms").normalize()
        H.loc[e:x - pd.Timedelta(days=1), r.sym] = r.dir      # доход дня d = close d / close d−1 у удерживаемых
    return H


def check_selection(T, C, INU):
    """H-T1-1a: в дни, когда T1 в рынке, доход удерживаемых монет минус доход остальных монет вселенной в ту же
    сторону (равные веса); ряд по дням, t_main (лаг 10); дни, где с любой стороны < 3 монет, пропускаются."""
    ret = C.pct_change()                              # аудит F5: доход дня d = close d / close d−1 (open d ≈ close d−1)
    H = held_by_day(T, C)                             # дни e..x−1: вход open e, выход open x
    INU = INU.shift(1, fill_value=False)              # вселенная известна на d−1
    out = {}
    for side, sg in (("long", 1), ("short", -1)):
        held = H == sg
        others = INU & ~held & ret.notna()
        nh, no = (held & ret.notna()).sum(1), others.sum(1)
        diff = sg * (ret.where(held).mean(1) - ret.where(others).mean(1))
        ok = (nh >= 3) & (no >= 3) & (H == sg).any(axis=1)
        s_ = diff[ok].dropna()
        r = {}
        for per, (a, b) in (("all", (K.P1[0], K.P2[1])), ("P1", K.P1), ("P2", K.P2)):
            x = s_[a:b]
            m, n, sd, t = K.block_t(x.to_numpy(), np.arange(len(x)), lag=10)
            r[per] = dict(mean_pct_day=100 * m, t_main=t, n_days=n)
        out[side] = r
    return out


def check_timing(T, C, INU, n_min=60, seed=3):
    """H-T1-1b: ряд чистой позиции T1 по дням × доход корзины (равные веса вселенной); нуль — круговой сдвиг ряда
    позиций на 60…N−60 дней. p ориентировочное (независимых сдвигов ~N/60)."""
    ret = C.pct_change()                              # аудит F5
    basket = ret.where(INU.shift(1, fill_value=False)).mean(1).fillna(0).to_numpy()
    H = held_by_day(T, C)
    pos = (H.sum(1) / INU.sum(1).clip(lower=1)).to_numpy()
    out = {}
    for per, (a, b) in (("all", (K.P1[0], K.P2[1])), ("P1", K.P1), ("P2", K.P2)):
        m = (C.index >= a) & (C.index <= b)
        p_, r_ = pos[m], basket[m]
        N = len(p_)
        stat = float(np.mean(p_ * r_))
        null = np.array([np.mean(np.roll(p_, k) * r_) for k in range(n_min, N - n_min)])
        out[per] = dict(stat=stat, p=float((null >= stat).mean()) if len(null) else None, n_shifts=int(len(null)),
                        independent_shifts_approx=int(N // n_min))
    return out


def check_random_geometry(T, C, TS, INU, ATR, P, n=1000, seed=11, weak5=None):
    """H-T1-1c: те же дни и сторона, случайная монета вселенной, те же правила стопа и выхода; средний R сделок
    T1 против 1 000 розыгрышей (95-й процентиль) в P1 и P2. Исходы случайных монет считаются один раз на пару
    (день, монета, сторона), розыгрыши — выбором из них."""
    rng = np.random.default_rng(seed)
    pool, pool_nt = {}, {}                 # аудит F4: второй пул без монет, которые сами проходят правило T1, и без монет T1
    for (sd, d), g in T.groupby(["sig_date", "dir"]):
        i = C.index.get_loc(sd)
        cands = list(C.columns[INU.loc[sd].to_numpy()])
        own_syms = set(g.sym)
        res_, trend_ = [], []
        for sym in cands:
            if not os.path.exists(f"{K15}/k15/{sym}.pkl") or np.isnan(TS.at[sd, sym]):
                continue
            tr = _trade_from(sym, i, d, C, TS, ATR, P)
            if tr and not tr.get("skipped") and not tr.get("open_end"):
                ts_v = TS.at[sd, sym]
                is_trend = (ts_v >= 0.5) if d == 1 else (ts_v <= -0.5 and (weak5 is None or bool(weak5.at[sd, sym])))
                res_.append(tr["R"])
                trend_.append(bool(is_trend) or sym in own_syms)
        pool[(sd, d)] = np.array(res_)
        pool_nt[(sd, d)] = np.array(res_)[~np.array(trend_, bool)] if res_ else np.array([])
    out = {}
    T = T.copy()
    T["per"] = K.period_of(pd.to_datetime(T.sig_date))
    for per in ("P1", "P2"):
        g = T[T.per == per]
        keys = [(r.sig_date, r.dir) for r in g.itertuples() if len(pool.get((r.sig_date, r.dir), [])) > 0]
        if not keys:
            continue
        draws = np.array([np.mean([rng.choice(pool[k]) for k in keys]) for _ in range(n)])
        real = float(g.R.mean())
        out[per] = dict(mean_R=real, rand_p95=float(np.percentile(draws, 95)), rand_median=float(np.median(draws)),
                        pass_=bool(real > np.percentile(draws, 95)), n_trades=int(len(keys)))
        keys2 = [(r.sig_date, r.dir) for r in g.itertuples() if len(pool_nt.get((r.sig_date, r.dir), [])) > 0]
        if keys2:
            dr2 = np.array([np.mean([rng.choice(pool_nt[k]) for k in keys2]) for _ in range(n)])
            real2 = float(g[[ (r.sig_date, r.dir) in set(keys2) for r in g.itertuples()]].R.mean())
            out[per].update(nontrend_mean_R=real2, nontrend_rand_p95=float(np.percentile(dr2, 95)),
                            nontrend_rand_median=float(np.median(dr2)), nontrend_pass=bool(real2 > np.percentile(dr2, 95)),
                            nontrend_n=int(len(keys2)))
    return out


def _port_block(TR, C, risk, max_side):
    T, real, M, dirs, Cst = portfolio(TR, C, risk, max_side)
    idx = C.index
    s20 = pd.Series(real, index=idx)
    vol = s20.std() * np.sqrt(365)
    # аудит F9: плечо к 20% годовых по прошлой волатильности (90 дней, со сдвигом), не по всей выборке
    tv = (s20.rolling(90, min_periods=30).std() * np.sqrt(365)).shift(1)
    lev = (0.20 / tv).replace([np.inf, -np.inf], np.nan).clip(upper=10).fillna(0)
    scaled = s20 * lev
    out = {}
    for nm, ser in (("limit_1p5", s20), ("vol20", scaled)):
        o = {}
        for per, (a, b) in (("all", (K.P1[0], K.P2[1])), ("P1", K.P1), ("P2", K.P2)):
            x = ser[a:b]
            o[per] = dict(sharpe=K.sharpe_daily(x), year_pct=100 * float(x.mean() * 365), maxdd_pct=100 * K.max_dd(x))
        o["monthly"] = K.monthly_summary(K.monthly(ser))
        out[nm] = o
    out["n_trades"] = int(len(T))
    out["max_margin_pct_5x"] = float(100 * (risk / T.stop_pct / LEV).max()) if len(T) else None
    out["max_open_side"] = max_side
    return out, T, s20, scaled


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    C, TS, INU, weak5, ATR, TURN, reg = load()
    P = Path15()
    res = {}
    for tag, mh in (("main", MAX_HOLD), ("sec_hold60", MAX_HOLD_SEC)):
        rows = []
        for sym in C.columns:
            if os.path.exists(f"{K15}/k15/{sym}.pkl"):
                rows += simulate_coin(sym, C, TS, INU, weak5, ATR, reg, P, max_hold=mh)
        TR = pd.DataFrame(rows)
        TR["turn"] = [TURN.at[d, s] if d in TURN.index else np.nan for d, s in zip(TR.sig_date, TR.sym)]
        TR.to_csv(os.path.join(OUT, f"t1_trades_{tag}.csv.gz"), index=False)
        r = {"n_signals": int(len(TR)), "skipped_wide_stop": int(TR.skipped.sum())}
        TT = TR[TR.skipped == 0].copy()
        TT["date"] = pd.to_datetime(TT.entry_t, unit="ms")
        TT["per"] = K.period_of(TT.date)
        TT["wk"] = K.week_key(TT.date)
        for leg, legs in (("long", (1,)), ("short", (-1,)), ("all", (1, -1))):
            g0 = TT[TT.dir.isin(legs)]
            for per in ("all", "P1", "P2"):
                g = g0 if per == "all" else g0[g0.per == per]
                if not len(g):
                    continue
                mean, nw, sd, t = K.block_t(g.R, g.wk, lag=2, conservative=True)
                r[f"trades_{leg}_{per}"] = dict(n=int(len(g)), mean_R=float(g.R.mean()), mean_R_gross=float(g.R_gross.mean()),
                                                median_R=float(g.R.median()), win=float((g.R > 0).mean()),
                                                t_week=t, n_weeks=nw, mde_R=K.mde(sd, nw) if nw > 2 else None,
                                                hold_days=float(g.hold_days.mean()), reasons=g.reason.value_counts().to_dict())
            if tag != "main" and leg != "long":
                continue
            Tl = TR[TR.dir.isin(legs)]
            pb, Tp, ser, scaled = _port_block(Tl, C, PORT_RISK, PORT_MAX_SIDE)
            r[f"portfolio_{leg}"] = pb
            if tag == "main":
                r[f"portfolio_{leg}_sec_0p5x3"] = _port_block(Tl, C, *PORT_SEC)[0]
                if leg != "all":
                    r[f"H1a_selection_{leg}"] = check_selection(Tp, C, INU)[("long" if leg == "long" else "short")]
                    r[f"H1b_timing_{leg}"] = check_timing(Tp, C, INU)
                    r[f"H1c_random_geometry_{leg}"] = check_random_geometry(TT[TT.dir.isin(legs)], C, TS, INU, ATR, P, weak5=weak5)
                if leg == "all":
                    ser.to_csv(os.path.join(OUT, "t1_portfolio_daily.csv"))
                    K.monthly(ser).to_csv(os.path.join(OUT, "t1_monthly_limit1p5.csv"), index=False)
                    K.monthly(scaled).to_csv(os.path.join(OUT, "t1_monthly_vol20.csv"), index=False)
        # вердикт класса А по ноге (v1.0): H-T1-2, H-T1-3, 1a, 1c
        if tag == "main":
            for leg in ("long", "short"):
                pb = r.get(f"portfolio_{leg}", {}).get("limit_1p5", {})
                ok2 = all((pb.get(p, {}).get("sharpe") or -9) >= 0.3 for p in ("P1", "P2"))
                ok3 = all(r.get(f"trades_{leg}_{p}", {}).get("mean_R", -9) >= 0.05 for p in ("P1", "P2"))
                ok1a = (r.get(f"H1a_selection_{leg}", {}).get("all", {}).get("t_main") or -9) > 2
                h1c = r.get(f"H1c_random_geometry_{leg}", {})
                ok1c = all(h1c.get(p, {}).get("pass_", False) for p in ("P1", "P2"))
                r[f"verdict_{leg}"] = dict(H2_sharpe=ok2, H3_meanR=ok3, H1a=ok1a, H1c=ok1c,
                                           verdict="допущено в тень, нашими данными не доказано" if (ok2 and ok3 and ok1a and ok1c)
                                           else "не прошло")
        res[tag] = r
    br = C["BTCUSDT"].pct_change()
    for per, (a, b) in (("P1", K.P1), ("P2", K.P2)):
        x = br[a:b]
        res[f"btc_hold_{per}"] = dict(sharpe=K.sharpe_daily(x), maxdd_pct=100 * float(((1 + x.fillna(0)).cumprod() /
                                       (1 + x.fillna(0)).cumprod().cummax() - 1).min()))
    with open(os.path.join(OUT, "t1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
