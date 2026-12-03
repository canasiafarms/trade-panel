"""RR1 — все стратегии с целью 2R/3R/5R при том же стопе (запись 02-prereg-SR1-EQ1-RR1-v1.0.md, раздел RR1).

    python -m own.rr1 run      # после строки в журнале 07.12
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from . import common as K
from . import sim15 as Z
from .rv1 import load_setups, Sym, holm, has15
from .st1 import one, one_fill, fill_start, swing_beyond, HOLD

OUT = os.environ.get("OWN_OUT", "/mnt/project-files/reports/strategies-2026-12-03/out")
PREREG = "/mnt/project-files/reports/strategies-2026-12-03/02-prereg-SR1-EQ1-RR1-v1.0.md"
TARGETS = {"T0": None, "T2": 2.0, "T3": 3.0, "T5": 5.0}


def simulate(S):
    rows = []
    for sym, g in S.groupby("symbol"):
        if not has15(sym):
            continue
        Y = Sym(sym)
        for r in g.itertuples():
            # аудит 03.12 F1: путь от исполнения (e_ms), не от сигнала; неисполненные — сделки нет
            if not (r.e_ms > 0 and r.avg_entry == r.avg_entry):
                continue
            d, e, s0 = r.d, r.avg_entry, r.stop
            lim = str(getattr(r, "entry_type", "limit")) != "market"
            fs_ = fill_start(Y, r.e_ms, e, lim)
            if fs_ is None:
                continue
            j0, kf = fs_
            dist = abs(e - s0)
            if not dist > 0:
                continue
            t1 = getattr(r, "target1", np.nan)
            base = dict(id=r.id, kind=r.kind, strategy=r.strategy, fam=r.fam, symbol=sym, d=d, t=int(r.t_ms),
                        stop_pct=dist / e)
            for v, k in TARGETS.items():
                tg = t1 if k is None else e + d * k * dist
                if tg != tg:
                    continue
                x = one_fill(Y, j0, kf, d, e, s0, tg, HOLD, lim)
                if x is None:
                    continue
                px, jx, code, fs = x
                Rg, Rn, cR = Z.trade_R(d, e, s0, px, code, fs, True)
                rows.append(dict(base, var=v, R=Rn, R_g=Rg, cost_R=cR, win=int(code == 1), time_exit=int(code in (0, 2)),
                                 t_exit=int(Y.t[jx]), tgt_R=abs(tg - e) / dist))
            # вторичная ячейка: T3 при стопе S4 (за зоной снятия)
            s4 = swing_beyond(Y, kf if lim else j0, d, s0, e)
            d4 = abs(e - s4)
            x = one_fill(Y, j0, kf, d, e, s4, e + d * 3 * d4, HOLD, lim)
            if x is not None and d4 > 0:
                px, jx, code, fs = x
                Rg, Rn, cR = Z.trade_R(d, e, s4, px, code, fs, True)
                rows.append(dict(base, var="T3_S4", R=Rn, R_g=Rg, cost_R=cR, win=int(code == 1),
                                 time_exit=int(code in (0, 2)), t_exit=int(Y.t[jx]), tgt_R=3.0))
    T = pd.DataFrame(rows)
    T["date"] = pd.to_datetime(T.t, unit="ms")
    T["per"] = K.period_of(T.date)
    T["day"] = T.date.dt.normalize()
    return T


def table(T):
    """Стратегия × цель: доля выигрышей, порог p* = (1 + c) / (1 + k) с фактическими издержками, EV до/после."""
    out = {}
    for (st, v), g in T.groupby(["strategy", "var"]):
        k = float(g.tgt_R.median())
        c = float(g.cost_R.mean())
        p_star = (1 + c) / (1 + k)
        w = float(g.win.mean())
        se = np.sqrt(w * (1 - w) / max(len(g), 1))
        out.setdefault(st, {})[v] = dict(n=int(len(g)), win=w, win_ci95=(w - 1.96 * se, w + 1.96 * se), p_star=p_star,
                                         gap_pp=100 * (w - p_star), time_exits=float(g.time_exit.mean()),
                                         EV_R=float(g.R.mean()), EV_R_gross=float(g.R_g.mean()), tgt_R_med=k, cost_R=c)
    return out


def paired(T, P, lag=12):
    """H-RR-1: EV(Tk) − EV(T0) парно по сигналу, t_main; минус то же у плацебо; H-RR-2: свой EV(T3) > 0, t_main > 2."""
    res, pv = {}, {}
    W = T.pivot_table(index=["id"], columns="var", values="R", aggfunc="first")
    meta = T.drop_duplicates("id").set_index("id")[["strategy", "per", "day"]]
    W = W.join(meta)
    WP = None
    if len(P):
        WP = P.pivot_table(index=["id"], columns="var", values="R", aggfunc="first").join(
            P.drop_duplicates("id").set_index("id")[["strategy", "per", "day"]])
    for st, g0 in W.groupby("strategy"):
        for v in ("T3", "T5"):
            r = {}
            for nm in ("P1", "P2"):
                g = g0[(g0.per == nm) & g0[v].notna() & g0["T0"].notna()]
                diff = g[v] - g["T0"]
                m, n, sd, t = K.block_t(diff, g.day, lag=lag)
                mo, no, sdo, to = K.block_t(g[v], g.day, lag=lag)
                rr = dict(n=int(len(g)), diff_R=m, t_diff=t, own_R=mo, t_own=to, mde=K.mde(sd, n) if n > 2 else None)
                if WP is not None:
                    gp = WP[(WP.strategy == st) & (WP.per == nm) & WP[v].notna() & WP["T0"].notna()]
                    ds = diff.groupby(g.day).mean()
                    dp = (gp[v] - gp["T0"]).groupby(gp.day).mean()
                    j = pd.concat([ds.rename("s"), dp.rename("p")], axis=1).dropna()
                    mx, nx, _, tx = K.block_t((j.s - j.p).to_numpy(), j.index.to_numpy(), lag=lag)
                    rr.update(excess_vs_placebo=mx, t_excess=tx)
                r[nm] = rr
            r["pass"] = bool((r["P1"]["diff_R"] >= 0.05) and (r["P1"]["t_diff"] or 0) > 3 and r["P2"]["diff_R"] > 0
                             and (r["P1"].get("excess_vs_placebo", 0) >= 0.05) and r["P1"]["own_R"] > 0
                             and (r["P1"]["t_own"] or 0) > 2)
            res[f"{st}_{v}"] = r
            t = r["P1"]["t_diff"]
            pv[f"{st}_{v}"] = float(1 - stats.norm.cdf(t)) if t == t else 1.0
    return res, pv


def run():
    assert os.path.exists(PREREG), "запись RR1 не заморожена"
    os.makedirs(OUT, exist_ok=True)
    S = load_setups()
    T = simulate(S)
    T.to_csv(os.path.join(OUT, "rr1_trades.csv.gz"), index=False)
    sig, plc = T[T.kind != "placebo"], T[T.kind == "placebo"]
    res = {"table_P1": table(sig[sig.per == "P1"]), "table_P2": table(sig[sig.per == "P2"])}
    o, pv = paired(sig, plc)
    res["paired"] = o
    res["holm_T3"] = holm({k: v for k, v in pv.items() if k.endswith("_T3")})
    res["holm_T5"] = holm({k: v for k, v in pv.items() if k.endswith("_T5")})
    with open(os.path.join(OUT, "rr1_result.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
