"""ST1 — геометрия стопа (запись до прогона, раздел ST1; правило Серёги R32). 15m, риск на депо одинаковый.

    python -m own.st1 run     # только после заморозки v1.0
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z
from .rv1 import load_setups, Sym, FAM, holm

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
HOLD = 288                     # 72 ч
EM = 0.08                      # аварийный стоп S5 и расстояние для размера S6
LEV, MMR = 5.0, 0.005          # S6: изолированная маржа, плечо 5×, поддерживающая маржа 0.5%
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


def simulate(S):
    rows = []
    for sym, g in S.groupby("symbol"):
        if not os.path.exists(f"{os.environ.get('PAPER_CACHE', '/home/user/paper_cache')}/k15/{sym}.pkl"):
            continue
        Y = Sym(sym)
        for r in g.itertuples():
            j0 = int(np.searchsorted(Y.t, r.t_ms, side="right"))       # проверка с бара после входа
            if j0 >= len(Y.t) - 2:
                continue
            d, e, s0 = r.d, r.avg_entry, r.stop
            tg = r.target1 if hasattr(r, "target1") else np.nan
            dist = abs(e - s0)
            if not dist > 0:
                continue
            stops = {"S1": s0, "S2": e - d * 2 * dist, "S3": e - d * 3 * dist,
                     "S4": swing_beyond(Y, j0, d, s0, e), "S5": e * (1 - d * EM)}
            base = dict(id=r.id, kind=r.kind, strategy=r.strategy, fam=r.fam, symbol=sym, d=d, t=int(r.t_ms),
                        stop_pct=dist / e)
            for v, st in stops.items():
                x = one(Y, j0, d, e, st, tg)
                if x is None:
                    continue
                px, jx, code, fs = x
                Rg, Rn, cR = Z.trade_R(d, e, st, px, code, fs, True)
                rows.append(dict(base, var=v, pct=RISK * Rn, pct_g=RISK * Rg, code=code, t_exit=int(Y.t[jx]),
                                 liq=0, risk_pct=abs(e - st) / e))
            # S6: без стопа, номинал = 1% / 8%, ликвидация при ходе −(1/LEV − MMR)
            liq = e * (1 - d * (1 / LEV - MMR))
            x = one(Y, j0, d, e, liq, tg)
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
    return pd.DataFrame(rows)


def paired(T, entry_set):
    out, pv = {}, {}
    W = T.pivot_table(index=["id"], columns="var", values="pct", aggfunc="first")
    meta = T.drop_duplicates("id").set_index("id")[["t", "kind"]]
    W = W.join(meta)
    W["date"] = pd.to_datetime(W.t, unit="ms")
    W["per"] = K.period_of(W.date)
    W["day"] = W.date.dt.normalize()
    for v in VARS[1:]:
        r = {}
        for nm in ("P1", "P2"):
            g = W[(W.per == nm) & W[v].notna() & W["S1"].notna()]
            diff = g[v] - g["S1"]
            m, n, sd, t = K.block_t(diff, g.day)
            r[nm] = dict(n=int(len(g)), diff_pct=100 * m, t_day=t, mde_pct=100 * K.mde(sd, n) if n > 2 else None,
                         mean_var_pct=100 * float(g[v].mean()), mean_S1_pct=100 * float(g["S1"].mean()))
        out[v] = r
        t = r["P1"]["t_day"]
        pv[f"{entry_set}_{v}"] = float(1 - stats.norm.cdf(t)) if t == t else 1.0
    return out, pv


def portfolio(T, var, risk=0.005, max_side=3):
    """Портфель по правилам проекта, сделки реализуются в момент выхода. Возвращает дневной P&L и метрики."""
    X = T[(T["var"] == var)].sort_values("t")
    scale = risk / RISK
    open_ = {1: [], -1: []}
    day_loss_n, day_pnl, week_pnl, month_pnl = {}, {}, {}, {}
    pause_until = -1
    taken = []
    for r in X.itertuples():
        for s in (1, -1):
            open_[s] = [x for x in open_[s] if x > r.t]
        dk = pd.Timestamp(r.t, unit="ms")
        dkey, wkey, mkey = dk.normalize(), (dk.isocalendar()[0], dk.isocalendar()[1]), (dk.year, dk.month)
        if r.t < pause_until:
            continue
        if day_loss_n.get(dkey, 0) >= 3 or day_pnl.get(dkey, 0) <= -0.03 or week_pnl.get(wkey, 0) <= -0.06:
            continue
        mp = month_pnl.get(mkey, 0)
        if mp <= -0.15:
            continue
        sc = scale * (0.5 if mp <= -0.10 else 1.0)
        if len(open_[r.d]) >= max_side:
            continue
        open_[r.d].append(r.t_exit)
        p = r.pct * sc
        xk = pd.Timestamp(r.t_exit, unit="ms")
        xd, xw, xm = xk.normalize(), (xk.isocalendar()[0], xk.isocalendar()[1]), (xk.year, xk.month)
        day_pnl[xd] = day_pnl.get(xd, 0) + p
        week_pnl[xw] = week_pnl.get(xw, 0) + p
        month_pnl[xm] = month_pnl.get(xm, 0) + p
        if p < 0:
            day_loss_n[xd] = day_loss_n.get(xd, 0) + 1
            if r.code == -1:
                pause_until = r.t_exit + 3_600_000
        taken.append((xk, p, r.liq))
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
    S = load_setups()
    if "in_prereg150" in S:
        S = S[S.in_prereg150 == 1]
    T = simulate(S)
    T.to_csv(os.path.join(OUT, "st1_trades.csv.gz"), index=False)
    res, pv = {}, {}
    sig = T[T.kind != "placebo"]
    for fam in ("L", "M"):
        o, p = paired(sig[sig.fam == fam], f"E-{fam}")
        res[f"paired_E-{fam}"] = o
        pv.update(p)
        o2, _ = paired(T[(T.kind == "placebo") & (T.fam == fam)], f"placebo-{fam}")
        res[f"paired_placebo_E-{fam}"] = o2
        res[f"portfolio_E-{fam}"] = {}
        for v in VARS:
            for nm, (a, b) in (("P1", K.P1), ("P2", K.P2)):
                aa, bb = (pd.Timestamp(x).value // 10 ** 6 for x in (a, b))
                X = sig[(sig.fam == fam) & (sig.t >= aa) & (sig.t <= bb + 86_400_000)]
                pr = portfolio(X, v)
                if pr:
                    res[f"portfolio_E-{fam}"][f"{v}_{nm}"] = pr[0]
                    pr[1].to_csv(os.path.join(OUT, f"st1_monthly_E-{fam}_{v}_{nm}.csv"), index=False)
    res["holm_P1_setups"] = holm(pv)
    with open(os.path.join(OUT, "st1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
