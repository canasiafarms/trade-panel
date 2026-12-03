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
MAX_HOLD = 60
COOLDOWN = 5
PORT_RISK, PORT_MAX_SIDE = 0.005, 3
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


def simulate_coin(sym, C, TS, INU, weak5, ATR, reg, P, legs=("L", "S"), stop_mode="S1"):
    """Сделки по одной монете (без портфельных ограничений). Решение по закрытию дня d, вход open d+1 (00:00 UTC).
    stop_mode (ST1): S1 исходный, S2/S3 — расстояние ×2/×3, S4 за дневным свингом, S5 аварийный 8%,
    S6 без стопа (ликвидация при 5× изолированной, номинал как у 8%). Входы одинаковы для всех вариантов."""
    t, o, h, l, c = P.get(sym)
    ft, fr = P.funding(sym)
    days = C.index
    cs = C[sym].to_numpy(float)
    ts_ = TS[sym].to_numpy(float)
    inu = INU[sym].to_numpy(bool)
    wk = weak5[sym].to_numpy(bool)
    atr = ATR[sym].to_numpy(float)
    rg = reg.to_numpy()
    trades = []
    i, n = 0, len(days)
    last_exit = -10 ** 9
    day_ms = (days.values.astype("datetime64[ms]").astype(np.int64))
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
        stop_pct = max(STOP_MIN, STOP_ATR * atr[i])
        if stop_pct > STOP_SKIP:
            trades.append(dict(sym=sym, dir=d, sig_date=days[i], skipped=1, stop_pct=stop_pct))
            i += 1
            continue
        t0 = day_ms[i] + D_MS                       # open дня i+1
        j0 = np.searchsorted(t, t0)
        if j0 >= len(t) or t[j0] - t0 > 4 * 3600_000:
            i += 1
            continue
        entry = o[j0]
        stop = entry * (1 - d * stop_pct)
        if stop_mode in ("S2", "S3"):
            stop = entry * (1 - d * stop_pct * (2 if stop_mode == "S2" else 3))
        elif stop_mode == "S4":
            stop = swing_d(cs, i, d, stop, entry, atr[i])
        elif stop_mode == "S5":
            stop = entry * (1 - d * 0.08)
        elif stop_mode == "S6":
            stop = entry * (1 - d * (1 / LEV - 0.005))
        risk_pct = abs(entry - stop) / entry
        best_close = entry
        reason, exit_px, exit_t = None, None, None
        k = i + 1                                   # день удержания (индекс дня)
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
            if sig_exit or k - i >= MAX_HOLD:
                if jb < len(t):
                    exit_px, exit_t, reason = o[jb], t[jb], ("signal" if sig_exit else "time")
                else:
                    exit_px, exit_t, reason = c[-1], t[-1], "delisted"
                break
            k += 1
        if reason is None:
            break                                   # открыта на конце открытого периода — не считаем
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
        trades.append(dict(sym=sym, dir=d, sig_date=days[i], entry_t=int(t0), exit_t=int(exit_t), entry=entry,
                           exit=exit_px, stop_pct=risk_pct, stop_pct_S1=stop_pct, R=R, R_gross=R_g,
                           fund_R=-fund / risk_pct, pct=pct, reason=reason, hold_days=(exit_t - t0) / D_MS,
                           skipped=0, stop_mode=stop_mode, liq=int(stop_mode == "S6" and reason == "stop")))
        last_exit = int(np.searchsorted(day_ms, exit_t, side="right") - 1)
        i = max(i + 1, last_exit)
    return trades


def portfolio(TR, C):
    """Портфель по правилам проекта: риск 0.5% на позицию, не больше 3 в сторону; при избытке — по обороту.
    Дневная переоценка по close. Возвращает принятые сделки и матрицы: зависящая от знака часть (цена + funding)
    без знака и издержки (от знака не зависят) — для перестановочного теста."""
    TR = TR[TR.skipped == 0].sort_values(["entry_t", "turn"], ascending=[True, False]).reset_index(drop=True)
    open_ = {1: [], -1: []}
    taken = []
    for r in TR.itertuples():
        for s_ in (1, -1):
            open_[s_] = [x for x in open_[s_] if x > r.entry_t]
        if len(open_[r.dir]) < PORT_MAX_SIDE:
            open_[r.dir].append(r.exit_t)
            taken.append(r.Index)
    T = TR.loc[taken].reset_index(drop=True)
    idx = C.index
    pos = {d: i for i, d in enumerate(idx)}
    M = np.zeros((len(T), len(idx)))            # ход цены × вес, БЕЗ знака позиции, плюс funding без знака
    Cst = np.zeros(len(idx))
    for a, r in enumerate(T.itertuples()):
        w = PORT_RISK / r.stop_pct
        e_day = pd.Timestamp(r.entry_t, unit="ms").normalize()
        x_day = pd.Timestamp(r.exit_t, unit="ms").normalize()
        rng = C[r.sym].loc[e_day:x_day]
        prev = r.entry
        for dday, px in rng.items():
            if dday == x_day:
                px = r.exit
            if np.isnan(px):
                continue
            M[a, pos[dday]] += w * (px / prev - 1)
            prev = px
        # funding: fund_R = -(сумма ставок × dir) / stop  ->  ставки без знака = -fund_R*stop*dir
        fund_raw = -r.fund_R * r.stop_pct * r.dir     # сумма ставок за удержание (лонг платит её)
        M[a, pos[x_day]] += -w * fund_raw              # для лонга (dir=+1) минус ставки; знак позиции ниже
        Cst[pos[e_day]] -= w * K.COST_SIDE
        Cst[pos[x_day]] -= w * K.COST_SIDE
    dirs = T["dir"].to_numpy(float)
    pnl = (M * dirs[:, None]).sum(0) + Cst
    return T, pnl, M, dirs, Cst


def perm_test(M, dirs, Cst, n=1000, seed=7):
    """Случайный знак сделок портфеля с той же долей лонгов: перестановка меток направления между сделками."""
    rng = np.random.default_rng(seed)
    return np.array([(M * rng.permutation(dirs)[:, None]).sum(0) + Cst for _ in range(n)])


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    C, TS, INU, weak5, ATR, TURN, reg = load()
    P = K15 and Path15()
    rows = []
    for sym in C.columns:
        if not os.path.exists(f"{K15}/k15/{sym}.pkl"):
            continue
        rows += simulate_coin(sym, C, TS, INU, weak5, ATR, reg, P)
    TR = pd.DataFrame(rows)
    TR["turn"] = [TURN.at[d, s] if d in TURN.index else np.nan for d, s in zip(TR.sig_date, TR.sym)]
    TR.to_csv(os.path.join(OUT, "t1_trades.csv.gz"), index=False)
    res = {"n_signals": int(len(TR)), "skipped_wide_stop": int(TR.skipped.sum())}
    TT = TR[TR.skipped == 0].copy()
    TT["date"] = pd.to_datetime(TT.entry_t, unit="ms")
    TT["per"] = K.period_of(TT.date)
    TT["wk"] = K.week_key(TT.date)
    for leg, m in (("all", TT.dir != 0), ("long", TT.dir == 1), ("short", TT.dir == -1)):
        for per in ("all", "P1", "P2"):
            g = TT[m & ((TT.per == per) if per != "all" else True)]
            if not len(g):
                continue
            mean, nw, sd, t = K.block_t(g.R, g.wk, lag=2, conservative=True)
            res[f"trades_{leg}_{per}"] = dict(n=int(len(g)), mean_R=float(g.R.mean()), mean_R_gross=float(g.R_gross.mean()),
                                              median_R=float(g.R.median()), win=float((g.R > 0).mean()),
                                              t_week=t, n_weeks=nw, mde_R=K.mde(sd, nw) if nw > 2 else None,
                                              hold_days=float(g.hold_days.mean()),
                                              reasons=g.reason.value_counts().to_dict())
    for leg, legs in (("all", (1, -1)), ("long", (1,)), ("short", (-1,))):
        Tl = TR[TR.dir.isin(legs)]
        T, real, M, dirs, Cst = portfolio(Tl, C)
        perm = perm_test(M, dirs, Cst)
        idx = C.index
        out = {}
        for per, (a, b) in (("all", (K.P1[0], K.P2[1])), ("P1", K.P1), ("P2", K.P2)):
            m = (idx >= a) & (idx <= b)
            sh = K.sharpe_daily(real[m])
            shp = np.array([K.sharpe_daily(p[m]) for p in perm])
            out[per] = dict(sharpe=sh, year_pct=100 * float(np.mean(real[m]) * 365), maxdd_pct=100 * K.max_dd(real[m]),
                            perm_p=float((shp >= sh).mean()), perm_median=float(np.nanmedian(shp)),
                            sharpe_sigma20=sh, n_trades=int(len(T)))
        out["monthly"] = K.monthly_summary(K.monthly(pd.Series(real, index=idx)))
        out["max_margin_pct_5x"] = float(100 * (PORT_RISK / T.stop_pct / LEV).max()) if len(T) else None
        res[f"portfolio_{leg}"] = out
        if leg == "all":
            pd.Series(real, index=idx).to_csv(os.path.join(OUT, "t1_portfolio_daily.csv"))
            K.monthly(pd.Series(real, index=idx)).to_csv(os.path.join(OUT, "t1_monthly.csv"), index=False)
    # сравнение: держать BTC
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
