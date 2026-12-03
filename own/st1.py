"""ST1 — геометрия стопа (запись до прогона, раздел ST1; правило Серёги R32). 15m, риск на депо одинаковый.

    python -m own.st1 run     # только после заморозки v1.0
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z
from .rv1 import load_setups, Sym, FAM, holm, has15
from .ladder import parse_fills, ladder_trade

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
HOLD = 7 * 96                  # 7 дней (v1.0 [F: B5]); 72 ч — вторичное
HOLD2 = 288
EM = 0.08                      # аварийный стоп S5 и расстояние для размера S6
LEV, MMR = 5.0, 0.02           # S6: изолированная маржа, плечо 5×, поддерживающая маржа осторожно 2% (v1.0) → ликвидация ≈ −18%
RISK = 0.01
VARS = ("S1", "S2", "S3", "S4", "S5", "S6")


def swing_beyond(Y, j_entry, d, s0, e):
    """S4: ближайший неснятый свинг-экстремум 1h (пивоты ±3, 7 дней до входа) за исходным стопом − 0.2·ATR1h(14).
    Нет такого в пределах 3× расстояния — 3×."""
    lo = max(0, j_entry - 7 * 96)
    t = Y.t[lo:j_entry]
    if len(t) < 48:
        return e - d * 3 * abs(e - s0)
    df = pd.DataFrame({"h": Y.h[lo:j_entry], "l": Y.l[lo:j_entry], "c": Y.c[lo:j_entry]},
                      index=pd.to_datetime(t, unit="ms"))
    H = df.resample("1h").agg({"h": "max", "l": "min", "c": "last"}).dropna()
    if len(H) < 10:
        return e - d * 3 * abs(e - s0)
    hh, ll, cc = H.h.to_numpy(), H.l.to_numpy(), H.c.to_numpy()
    a1h = Z.atr(hh, ll, cc, 14)[-1]
    a1h = a1h if a1h == a1h else 0.0
    cap = e - d * 3 * abs(e - s0)
    best = None
    for i in range(3, len(H) - 3):
        if d == 1:
            if ll[i] == ll[i - 3:i + 4].min() and ll[i] < s0 and ll[i] > cap:
                if ll[i + 1:].min() >= ll[i]:          # не снят после образования
                    best = ll[i] if best is None else max(best, ll[i])
        else:
            if hh[i] == hh[i - 3:i + 4].max() and hh[i] > s0 and hh[i] < cap:
                if hh[i + 1:].max() <= hh[i]:
                    best = hh[i] if best is None else min(best, hh[i])
    if best is None:
        return cap
    return best - d * 0.2 * a1h


def one(Y, j0, d, e, st, tg, n=HOLD):
    px, jx, code = Z.run_trade(Y.o, Y.h, Y.l, Y.c, j0, n, d, e, st, tg)
    if px != px:
        return None
    fs = Y.fund(Y.t[j0], Y.t[jx])
    return px, jx, code, fs


BAR = 900_000


def fill_start(Y, e_ms, e, limit):
    """Аудит 03.12 (F2, правила Fable §5). entry_time = закрытие 15m-бара исполнения, т. е. Y.t[k] = e_ms —
    первый живой бар после него. Возвращает (k, kf): k — первый бар пути, kf — бар исполнения (k − 1).
    Цена входа обязана лежать внутри бара исполнения (лимитка) или быть его закрытием (рынок): иначе None."""
    k = int(np.searchsorted(Y.t, e_ms, side="left"))
    if k <= 0 or k >= len(Y.t) - 2 or Y.t[k] != e_ms:
        return None
    kf = k - 1
    tol = 1e-6 * e
    if limit:
        if not (Y.l[kf] - tol <= e <= Y.h[kf] + tol):
            return None
    return k, kf


def one_fill(Y, k, kf, d, e, st, tg, n=HOLD, limit=True):
    """Бар исполнения лимиткой: стоп считается (касание стопа в баре исполнения = стоп), цель нет. Дальше — путь с k."""
    if limit:
        hit = Y.l[kf] <= st if d == 1 else Y.h[kf] >= st
        if hit:
            return st, kf, -1, 0.0
    return one(Y, k, d, e, st, tg, n)


LADDER = os.environ.get("OWN_LADDER", "1") == "1"
LADDER_STATS = {}


def _ladder_rows(Y, r, sym, n):
    """Лимитки по ступеням (own/ladder.py). База стопов S2/S3/S5/S6 — плановая средняя всех ступеней (известна при
    решении), риск варианта = Σ доля·|цена ступени − стоп| (если исполнятся все ступени). Возвращает строки,
    [] (ни одной ступени не исполнено) или код ошибки (str)."""
    steps = parse_fills(r.fills_detail)
    if not any(s_["filled"] for s_ in steps):
        return []
    d, s0 = r.d, r.stop
    qs = sum(s_["q"] for s_ in steps)
    pbar = sum(s_["q"] * s_["p"] for s_ in steps) / qs
    dist = abs(pbar - s0)
    if not dist > 0 or any(d * (s_["p"] - s0) <= 0 for s_ in steps):
        return "stop_inside_ladder"
    tg = r.target1 if hasattr(r, "target1") else np.nan
    f0 = min(s_["t"] for s_ in steps if s_["filled"] and s_["t"] is not None) if all(
        s_["t"] is not None for s_ in steps if s_["filled"]) else None
    if f0 is None:
        return "no_time"
    kf0 = int(np.searchsorted(Y.t, f0, side="left")) - 1
    stops = {"S1": s0, "S2": pbar - d * 2 * dist, "S3": pbar - d * 3 * dist,
             "S4": swing_beyond(Y, max(kf0, 0), d, s0, pbar), "S5": pbar * (1 - d * EM)}
    base = dict(id=r.id, kind=r.kind, strategy=r.strategy, fam=r.fam, symbol=sym, d=d, t=int(r.t_ms), e_ms=int(f0),
                stop_pct=dist / pbar, ladder=1)
    out = []
    for v, st in stops.items():
        x = ladder_trade(Y, d, steps, st, tg, n, Z.COST_SIDE, Z.COST_MAKER)
        if x is None:
            return []
        if x["bad"]:
            return x["bad"]
        out.append(dict(base, var=v, pct=RISK * x["R_net"], pct_g=RISK * x["R_g"], code=x["code"],
                        t_exit=int(Y.t[x["j_exit"]]), liq=0, risk_pct=abs(pbar - st) / pbar, q_fill=x["q_filled"] / qs))
    liq = pbar * (1 - d * (1 / LEV - MMR))
    x = ladder_trade(Y, d, steps, liq, tg, n, Z.COST_SIDE, Z.COST_MAKER)
    if x and not x["bad"]:
        notional = RISK / EM
        fq = x["q_filled"] / qs
        if x["code"] == -1:
            pct = -notional * fq / LEV - notional * fq * Z.COST_MAKER
        else:
            pct = notional * x["R_net"] * x["risk_plan"] / (qs * pbar)
        out.append(dict(base, var="S6", pct=pct, pct_g=notional * x["R_g"] * x["risk_plan"] / (qs * pbar),
                        code=x["code"], t_exit=int(Y.t[x["j_exit"]]), liq=int(x["code"] == -1), risk_pct=EM, q_fill=fq))
    return out


def simulate(S, n=HOLD):
    rows = []
    n_bad_fill = [0]
    n_ladder = {"ok": 0, "bad": {}}
    chunks = []                                        # строки по монетам → DataFrame (память: dict на строку дорог)
    for sym, g in S.groupby("symbol"):
        if rows:
            chunks.append(pd.DataFrame(rows))
            rows = []
        if not has15(sym):
            continue
        Y = Sym(sym)
        for r in g.itertuples():
            lim0 = str(getattr(r, "entry_type", "limit")) != "market"
            fd = getattr(r, "fills_detail", None)
            if LADDER and lim0 and isinstance(fd, str) and fd:
                out = _ladder_rows(Y, r, sym, n)
                if isinstance(out, str):
                    n_ladder["bad"][out] = n_ladder["bad"].get(out, 0) + 1
                elif out:
                    n_ladder["ok"] += 1
                    rows += out
                continue
            if not (r.e_ms > 0 and r.avg_entry == r.avg_entry):          # не исполнена — сделки нет
                continue
            d, e, s0 = r.d, r.avg_entry, r.stop
            lim = str(getattr(r, "entry_type", "limit")) != "market"
            fs_ = fill_start(Y, r.e_ms, e, lim)
            if fs_ is None:
                n_bad_fill[0] += 1
                continue
            j0, kf = fs_
            tg = r.target1 if hasattr(r, "target1") else np.nan
            dist = abs(e - s0)
            if not dist > 0:
                continue
            stops = {"S1": s0, "S2": e - d * 2 * dist, "S3": e - d * 3 * dist,
                     "S4": swing_beyond(Y, kf if lim else j0, d, s0, e), "S5": e * (1 - d * EM)}
            base = dict(id=r.id, kind=r.kind, strategy=r.strategy, fam=r.fam, symbol=sym, d=d, t=int(r.t_ms), e_ms=int(r.e_ms),
                        stop_pct=dist / e)
            for v, st in stops.items():
                x = one_fill(Y, j0, kf, d, e, st, tg, n, lim)
                if x is None:
                    continue
                px, jx, code, fs = x
                Rg, Rn, cR = Z.trade_R(d, e, st, px, code, fs, True)
                rows.append(dict(base, var=v, pct=RISK * Rn, pct_g=RISK * Rg, code=code, t_exit=int(Y.t[jx]),
                                 liq=0, risk_pct=abs(e - st) / e))
            # S6: без стопа, номинал = 1% / 8%, ликвидация при ходе −(1/LEV − MMR)
            liq = e * (1 - d * (1 / LEV - MMR))
            x = one_fill(Y, j0, kf, d, e, liq, tg, n, lim)
            if x is not None:
                px, jx, code, fs = x
                notional = RISK / EM
                if code == -1:
                    pct = -notional / LEV - notional * Z.COST_SIDE          # потеря маржи + комиссия входа
                else:
                    gross = d * (px / e - 1)
                    pct = notional * (gross - Z.COST_SIDE - (Z.COST_MAKER if code == 1 else Z.COST_SIDE) - d * fs)
                rows.append(dict(base, var="S6", pct=pct, pct_g=notional * d * (px / e - 1), code=code,
                                 t_exit=int(Y.t[jx]), liq=int(code == -1), risk_pct=EM))
    print(f"simulate: пропущено из-за цены входа вне бара исполнения / нет бара: {n_bad_fill[0]}; лесенка: {n_ladder}", flush=True)
    LADDER_STATS.update(n_ladder)
    if rows:
        chunks.append(pd.DataFrame(rows))
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _wide(T):
    W = T.pivot_table(index=["id"], columns="var", values="pct", aggfunc="first")
    meta = T.drop_duplicates("id").set_index("id")[["t", "kind"]]
    W = W.join(meta)
    W["date"] = pd.to_datetime(W.t, unit="ms")
    W["per"] = K.period_of(W.date)
    W["day"] = W.date.dt.normalize()
    return W


def paired(T, P, entry_set, lag=12):
    """v1.0 [F: B5]: вариант проходит, если (1) свой средний результат > 0, t_main > 2; (2) «вариант − S1» у сигналов
    больше той же разницы у placebo на ≥ 0.05% депо, t_main > 3 (ряд по дням: разница сигналов − разница плацебо)."""
    out, pv = {}, {}
    W, WP = _wide(T), _wide(P) if len(P) else None
    for v in VARS[1:]:
        r = {}
        for nm in ("P1", "P2"):
            g = W[(W.per == nm) & W[v].notna() & W["S1"].notna()]
            diff = g[v] - g["S1"]
            m, n, sd, t = K.block_t(diff, g.day, lag=lag)
            mo, no, sdo, to = K.block_t(g[v], g.day, lag=lag)
            rr = dict(n=int(len(g)), diff_pct=100 * m, t_diff=t, mde_pct=100 * K.mde(sd, n) if n > 2 else None,
                      own_pct=100 * mo, t_own=to, mean_S1_pct=100 * float(g["S1"].mean()))
            if WP is not None:
                gp = WP[(WP.per == nm) & WP[v].notna() & WP["S1"].notna()]
                ds = diff.groupby(g.day).mean()
                dp = (gp[v] - gp["S1"]).groupby(gp.day).mean()
                j = pd.concat([ds.rename("s"), dp.rename("p")], axis=1).dropna()
                mx, nx, sdx, tx = K.block_t((j.s - j.p).to_numpy(), j.index.to_numpy(), lag=lag)
                rr.update(placebo_diff_pct=100 * float(dp.mean()) if len(dp) else None, excess_pct=100 * mx, t_excess=tx,
                          n_days_both=nx)
            ok1 = rr["own_pct"] > 0 and (to == to and to > 2)
            ok2 = rr.get("excess_pct") is not None and rr["excess_pct"] >= 0.05 and (rr.get("t_excess", float("nan")) or 0) > 3
            rr["verdict_raw"] = ("зарабатывает и лучше S1 сверх плацебо" if ok1 and ok2 else
                                 "теряет меньше за счёт размера и издержек" if m > 0 else "не лучше")
            r[nm] = rr
        out[v] = r
        t = r["P1"].get("t_excess", float("nan"))
        pv[f"{entry_set}_{v}"] = float(1 - stats.norm.cdf(t)) if t == t else 1.0
    return out, pv


def portfolio(T, var, risk=0.005, max_side=3, limits=True, seed=1):
    """Портфель по правилам проекта. P&L сделки реализуется в момент её выхода; лимиты дня/недели/месяца и пауза
    после стопа видят только уже закрытые к моменту входа сделки (исправление 03.12: раньше P&L писался в счётчики
    в момент входа — подсмотр будущего)."""
    import heapq
    X = T[(T["var"] == var)].copy()
    if "e_ms" in X:                # слот занимается в момент исполнения заявки (исправление 03.12: неисполненные
        X["t"] = X["e_ms"].astype("int64")   # заявки не должны «знать» заранее, что не исполнятся)
    # исправление 03.12 ~18:40 UTC: t_exit в сделках — ОТКРЫТИЕ бара выхода; выход известен только на его закрытии.
    # Без сдвига стоп в баре исполнения «реализовывался» раньше исполнения других заявок того же бара (подсмотр 15 мин).
    X["t_exit"] = X["t_exit"].astype("int64") + 900_000
    X = X.sample(frac=1, random_state=seed).sort_values("t", kind="stable")   # одновременные — в случайном порядке
    scale = risk / RISK
    open_ = {1: [], -1: []}
    day_loss_n, day_pnl, week_pnl, month_pnl = {}, {}, {}, {}
    pend = []                      # (t_exit, seq, p, code)
    st = {"pause": -1}
    taken = []

    def realize(upto):
        while pend and pend[0][0] < upto:          # строго раньше: выход и вход на одном закрытии бара одновременны
            tx, _, p, code = heapq.heappop(pend)
            xk = pd.Timestamp(tx, unit="ms")
            xd, xw, xm = xk.normalize(), (xk.isocalendar()[0], xk.isocalendar()[1]), (xk.year, xk.month)
            day_pnl[xd] = day_pnl.get(xd, 0) + p
            week_pnl[xw] = week_pnl.get(xw, 0) + p
            month_pnl[xm] = month_pnl.get(xm, 0) + p
            if p < 0:
                day_loss_n[xd] = day_loss_n.get(xd, 0) + 1
                if code == -1:
                    st["pause"] = max(st["pause"], tx + 3_600_000)

    for k, r in enumerate(X.itertuples()):
        realize(r.t)
        for s in (1, -1):
            open_[s] = [x for x in open_[s] if x > r.t]
        dk = pd.Timestamp(r.t, unit="ms")
        dkey, wkey, mkey = dk.normalize(), (dk.isocalendar()[0], dk.isocalendar()[1]), (dk.year, dk.month)
        if limits and r.t < st["pause"]:
            continue
        if limits and (day_loss_n.get(dkey, 0) >= 3 or day_pnl.get(dkey, 0) <= -0.03 or week_pnl.get(wkey, 0) <= -0.06):
            continue
        mp = month_pnl.get(mkey, 0) if limits else 0.0
        if mp <= -0.15:
            continue
        sc = scale * (0.5 if mp <= -0.10 else 1.0)
        if len(open_[r.d]) >= max_side:
            continue
        open_[r.d].append(r.t_exit)
        p = r.pct * sc
        heapq.heappush(pend, (r.t_exit, k, p, r.code))
        taken.append((pd.Timestamp(r.t_exit, unit="ms"), p, r.liq))
    if not taken:
        return {}
    P = pd.DataFrame(taken, columns=["t", "p", "liq"]).set_index("t").sort_index()
    daily = P.p.groupby(P.index.normalize()).sum()
    M = K.monthly(daily)
    res = dict(n=int(len(P)), mean_trade_pct=100 * float(P.p.mean()), win=float((P.p > 0).mean()),
               worst_trade_pct=100 * float(P.p.min()), worst1pct_pct=100 * float(P.p.quantile(0.01)),
               maxdd_pct=100 * K.max_dd(daily.to_numpy()), liquidations=int(P.liq.sum()))
    res.update(K.monthly_summary(M))
    res["worst_month_dd_pct"] = float(M.dd_pct.min()) if len(M) else None
    return res, M


def run():
    assert os.path.exists("/mnt/project-files/reports/strategies-2026-12-03/00-prereg-v1.0.md"), "запись не заморожена"
    os.makedirs(OUT, exist_ok=True)
    S = load_setups()                      # вселенная прогона панели (198 монет в P1), не prereg150 (v1.0 [F: B3])
    res, pv = {}, {}
    tags = (("main_7d", HOLD), ("sec_72h", HOLD2)) if os.environ.get("OWN_ST1_SEC", "1") == "1" else (("main_7d", HOLD),)
    for tag, n in tags:
        T = simulate(S, n)
        T.to_csv(os.path.join(OUT, f"st1_trades_{tag}.csv.gz"), index=False)
        sig, plc = T[T.kind != "placebo"], T[T.kind == "placebo"]
        for fam in ("L", "M"):
            o, p = paired(sig[sig.fam == fam], plc[plc.fam == fam], f"E-{fam}")
            res[f"{tag}_paired_E-{fam}"] = o
            if tag == "main_7d":
                pv.update(p)
            for lim in ((True, False) if tag == "main_7d" else (True,)):
                key = f"{tag}_portfolio_E-{fam}" + ("" if lim else "_nolimits")
                res[key] = {}
                for v in VARS:
                    for nm, (a, b) in (("P1", K.P1), ("P2", K.P2)):
                        aa, bb = (pd.Timestamp(x).value // 10 ** 6 for x in (a, b))
                        X = sig[(sig.fam == fam) & (sig.t >= aa) & (sig.t <= bb + 86_400_000)]
                        pr = portfolio(X, v, limits=lim)
                        if pr:
                            res[key][f"{v}_{nm}"] = pr[0]
                            pr[1].to_csv(os.path.join(OUT, f"st1_monthly_{key}_{v}_{nm}.csv"), index=False)
    res["holm_P1_setups"] = holm(pv)
    res["ladder_stats"] = LADDER_STATS
    res["note"] = "E-T1 — отдельным прогоном t1.simulate_coin(stop_mode=S1..S6)"
    with open(os.path.join(OUT, "st1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
